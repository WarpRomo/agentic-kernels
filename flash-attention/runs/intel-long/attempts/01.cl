// Flash Attention for Intel GPUs without matrix units: a register-blocked matrix product.
//
// `pack` runs once before `attention` and hands it K in a buffer of [heads, padded, D], where
// `padded` is the length rounded up to 16. It turns every 16 rows of K on their side:
// [heads, padded / 16, D, 16], so one register holds one channel of 16 keys.
//
// `attention` runs in groups of 16 lanes, which form one sub-group. Each group owns M rows of Q of one
// head. The next line sets M for heads of 64 and 128 channels.
// ROWS 64:10 128:7
//
// A group walks over K and V once, 16 rows at a time. Q, the scores and the sums of its M rows stay in
// registers, so every value it loads is used M times.
//
// Inputs and outputs are FP16. All sums are 32-bit.
//
// Build options: -DD=64 or 128, -DM=<rows of Q per group>, -DCAUSAL=0 or 1
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

#define UNROLL __attribute__((opencl_unroll_hint(128)))
#define PARTS (D / 16)  // registers (of 16 channels) per row
#define HEADROOM 60.0f  // a weight may reach 2^60 before the sums are scaled down

__kernel void pack(__global const half* k, __global half* packed, int length) {
    const int c = get_global_id(0), row = get_global_id(1), head = get_global_id(2);
    const int padded = get_global_size(1);
    packed[((long)head * padded + (row & ~15)) * D + c * 16 + (row & 15)] =
        row < length ? k[((long)head * length + row) * D + c] : 0;
}

half8 load8(__global const half* p) {
    return as_half8(intel_sub_group_block_read_us8((__global const ushort*)p));
}

// One row of Q or V: every lane gets each 16th channel.
#if D == 128
#define ROW half8
#define load_row load8
#else
#define ROW half4
half4 load_row(__global const half* p) {
    return as_half4(intel_sub_group_block_read_us4((__global const ushort*)p));
}
#endif

// `scale` is log2(e) / sqrt(D), so 2^(score * scale) is e^(score / sqrt(D)).
__attribute__((intel_reqd_sub_group_size(16))) __kernel void attention(
    __global const half* restrict q_all, __global const half* restrict packed_all,
    __global const half* restrict v_all, __global half* restrict out_all, int q_length, int kv_length,
    float scale) {
    const int lane = get_sub_group_local_id(), first_row = get_group_id(0) * M;
    const long head = get_group_id(1);
    const int padded = (kv_length + 15) & ~15;
    __global const half* q_head = q_all + head * q_length * D;
    __global const half* k = packed_all + head * padded * D;
    __global const half* v = v_all + head * kv_length * D;
    __global half* out = out_all + head * q_length * D;

    // The last group may have fewer than M rows left. It then repeats the last row.
    half q[M][PARTS];
    float sum[M][PARTS], total[M], top[M];
    UNROLL for (int m = 0; m < M; m++) {
        const int row = min(first_row + m, q_length - 1);
        const ROW x = load_row(q_head + (long)row * D);
        UNROLL for (int p = 0; p < PARTS; p++) q[m][p] = x[p];
        UNROLL for (int p = 0; p < PARTS; p++) sum[m][p] = 0;
        total[m] = 0;
        top[m] = 0;
    }

    const int last_row = min(first_row + M, q_length) - 1;
    const int end = CAUSAL ? min(last_row + 1, kv_length) : kv_length;
    for (int t = 0; t < end; t += 16) {
        // Scores of M rows with 16 keys, one key per lane.
        float s[M];
        UNROLL for (int m = 0; m < M; m++) s[m] = 0;
        UNROLL for (int p = 0; p < PARTS; p++) {
            float wide[M];
            UNROLL for (int m = 0; m < M; m++) {
                // Hides that q never changes. Else the compiler prepares all its channels before the
                // loop, one register each, and spills.
                __asm__ volatile("" : "+rw"(q[m][p]));
                wide[m] = convert_float(q[m][p]);
            }
            UNROLL for (int half_part = 0; half_part < 2; half_part++) {
                const half8 keys = load8(k + (long)t * D + (p * 16 + half_part * 8) * 16);
                UNROLL for (int c = 0; c < 8; c++) {
                    const float key = convert_float(keys[c]);
                    UNROLL for (int m = 0; m < M; m++)
                        s[m] = mad(sub_group_broadcast(wide[m], half_part * 8 + c), key, s[m]);
                }
            }
        }

        // Keys that a row may not see, and those past the end, get no weight.
        float highest = -INFINITY;
        const bool edge = t + 16 > (CAUSAL ? min(first_row + 1, kv_length) : kv_length);
        UNROLL for (int m = 0; m < M; m++) s[m] = mad(s[m], scale, -top[m]);
        if (edge) {
            UNROLL for (int m = 0; m < M; m++) {
                const int row = min(first_row + m, q_length - 1);
                const int seen = CAUSAL ? min(row + 1, kv_length) : kv_length;
                s[m] = t + lane < seen ? s[m] : -INFINITY;
            }
        }
        UNROLL for (int m = 0; m < M; m++) highest = fmax(highest, s[m]);

        // Weights are relative to 2^top. `top` starts as the largest score of the first 16 keys and only
        // moves when a weight would pass 2^HEADROOM. It never exceeds the largest score so far, so
        // whatever underflows is below 2^-126 of the total.
        if (t == 0 || sub_group_any(highest > HEADROOM)) {
            UNROLL for (int m = 0; m < M; m++) {
                float up = sub_group_reduce_max(s[m]);
                if (t != 0) up = fmax(up, 0.0f);
                const float shrink = t == 0 ? 0.0f : exp2(-up);
                s[m] -= up;
                top[m] += up;
                total[m] *= shrink;
                UNROLL for (int p = 0; p < PARTS; p++) sum[m][p] *= shrink;
            }
        }
        UNROLL for (int m = 0; m < M; m++) {
            s[m] = exp2(s[m]);
            total[m] += s[m];
        }

        // Add 16 rows of V, times their weights. Rows past the end have no weight: read the last one.
        UNROLL for (int i = 0; i < 16; i++) {
            __global const half* values = v + (long)min(t + i, kv_length - 1) * D;
            const ROW x = load_row(values);
            UNROLL for (int p = 0; p < PARTS; p++) {
                const float value = convert_float(x[p]);
                UNROLL for (int m = 0; m < M; m++)
                    sum[m][p] = mad(sub_group_broadcast(s[m], i), value, sum[m][p]);
            }
        }
    }

    UNROLL for (int m = 0; m < M; m++) {
        const int row = min(first_row + m, q_length - 1);
        const float share = 1 / sub_group_reduce_add(total[m]);
        UNROLL for (int p = 0; p < PARTS; p++)
            intel_sub_group_block_write_us((__global ushort*)(out + (long)row * D + p * 16),
                                           as_ushort(convert_half(sum[m][p] * share)));
    }
}
