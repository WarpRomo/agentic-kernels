// Flash Attention for Intel GPUs without matrix units, in OpenCL.
//
// Same algorithm as the best NVIDIA kernel, including the guessed maximum. The matrix
// multiply is different, because here it has to be built from plain vector instructions:
//
//  - 16 lanes work as one unit (a sub-group). It owns M rows of Q and needs no partner, so
//    there is no shared memory and no waiting for others.
//  - scores = Q K^T is built up one channel at a time: 16 rows of K in the 16 lanes, times
//    one number of Q. That needs K turned on its side, so `pack` does that once first.
//  - out = P V goes one row of V at a time, 16 channels in the 16 lanes.
//
// Inputs and outputs are FP16. All sums are 32-bit.
//
// v2 keeps Q in registers as FP16 instead of FP32. That leaves room for more rows, which
// matters most with a head size of 128.
//
// v3 reads K and V 256 bytes per request instead of 32. With so few rows of Q per sub-group,
// each number read is used only M times, so the sheer count of requests held the math back.
//
// With 128 channels, Q is read again for every tile, 16 channels at a time, rather than held
// in registers. That makes room for 8 rows, so each number of K and V is used more often.
//
// ROWS 64:7 128:8
// Build options: -DD=64 or 128, -DM=<rows of Q per sub-group>, -DCAUSAL=0 or 1
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

#define PARTS (D / 16)
#define LIMIT 1e6f
#define KEEP_Q (D == 64)  // hold Q in registers, or read it again for every tile
#define READ(p) as_half(intel_sub_group_block_read_us((const __global ushort*)(p)))
// 8 neighbouring registers' worth (256 bytes) in a single memory request
#define READ8(p) as_half8(intel_sub_group_block_read_us8((const __global ushort*)(p)))
// Every loop over registers must unroll: an index only known at run time would push them to memory.
#define UNROLL __attribute__((opencl_unroll_hint))
#define LANES __attribute__((intel_reqd_sub_group_size(16)))

// K [heads, length, D] -> [heads, length / 16, D, 16]. Rows past the end become zeros.
__kernel void pack(__global const half* k, __global half* packed, int length) {
    const int c = get_global_id(0), row = get_global_id(1), head = get_global_id(2);
    const int padded = get_global_size(1);
    const long from = ((long)head * length + row) * D + c;
    const long to = ((long)head * padded + (row & ~15)) * D + c * 16 + (row & 15);
    packed[to] = row < length ? k[from] : 0;
}

LANES __kernel void attention(__global const half* q_all, __global const half* packed_all,
                              __global const half* v_all, __global half* out_all, int q_length,
                              int kv_length, float scale) {
    const int lane = get_sub_group_local_id();
    const int first = get_group_id(0) * M;
    const long head = get_group_id(1);
    const int padded = (kv_length + 15) & ~15;
    __global const half* packed = packed_all + head * padded * D;
    __global const half* v = v_all + head * kv_length * D;
    __global const half* q_rows = q_all + head * q_length * D;
    __global half* out = out_all + head * q_length * D;

    // Rows past the end of Q repeat the last one. Their results are never written.
    half q[M][PARTS];
    float o[M][PARTS], total[M], top[M];
    UNROLL for (int m = 0; m < M; m++) {
        total[m] = 0;
        top[m] = -INFINITY;
        UNROLL for (int i = 0; i < PARTS; i++) {
            if (KEEP_Q) q[m][i] = READ(q_rows + min(first + m, q_length - 1) * D + i * 16);
            o[m][i] = 0;
        }
    }

    const int end = CAUSAL ? min(first + M, kv_length) : kv_length;
    for (int t = 0; t < end; t += 16) {
        float s[M];
        UNROLL for (int m = 0; m < M; m++) s[m] = 0;
        __global const half* tile = packed + t * D;
        // Always 0, but the compiler can't tell. Otherwise it would move the reads of Q out of
        // this loop, and back into registers.
        const int zero = t >> 30;
        UNROLL for (int i = 0; i < PARTS; i++) {
            float q_part[M];
            UNROLL for (int m = 0; m < M; m++)
                q_part[m] = convert_float(
                    KEEP_Q ? q[m][i]
                           : READ(q_rows + min(first + m, q_length - 1) * D + i * 16 + zero));
            UNROLL for (int half_part = 0; half_part < 2; half_part++) {
                const half8 block = READ8(tile + (i * 2 + half_part) * 128);
                UNROLL for (int j = 0; j < 8; j++) {
                    const float k = convert_float(block[j]);
                    UNROLL for (int m = 0; m < M; m++)
                        s[m] = mad(sub_group_broadcast(q_part[m], half_part * 8 + j), k, s[m]);
                }
            }
        }

        const bool all_visible = t + 16 <= (CAUSAL ? min(first + 1, kv_length) : kv_length);
        float p[M];
        int fits = 1;
        UNROLL for (int m = 0; m < M; m++) {
            p[m] = native_exp2(mad(s[m], scale, -top[m]));
            if (!all_visible && t + lane >= (CAUSAL ? min(first + m + 1, kv_length) : kv_length)) p[m] = 0;
            fits &= !(p[m] > LIMIT);
        }
        if (sub_group_any(!fits)) {  // rare: move the reference up and redo
            UNROLL for (int m = 0; m < M; m++) {
                const bool visible =
                    t + lane < (CAUSAL ? min(first + m + 1, kv_length) : kv_length);
                const float best =
                    fmax(top[m], sub_group_reduce_max(visible ? s[m] * scale : -INFINITY));
                const float shrink = native_exp2(top[m] - best);
                top[m] = best;
                total[m] *= shrink;
                UNROLL for (int i = 0; i < PARTS; i++) o[m][i] *= shrink;
                p[m] = visible ? native_exp2(mad(s[m], scale, -best)) : 0;
            }
        }
        UNROLL for (int m = 0; m < M; m++) total[m] += p[m];

        if (t + 16 <= kv_length) {
            // One request holds one row of V if D is 128, two if D is 64.
            UNROLL for (int b = 0; b < D / 8; b++) {
                const half8 block = READ8(v + t * D + b * 128);
                UNROLL for (int j = 0; j < 8; j++) {
                    const int n = (b * 8 + j) / PARTS, i = (b * 8 + j) % PARTS;
                    const float x = convert_float(block[j]);
                    UNROLL for (int m = 0; m < M; m++)
                        o[m][i] = mad(sub_group_broadcast(p[m], n), x, o[m][i]);
                }
            }
        } else {
            for (int n = 0; n < kv_length - t; n++)
                UNROLL for (int i = 0; i < PARTS; i++) {
                    const float x = convert_float(READ(v + (t + n) * D + i * 16));
                    UNROLL for (int m = 0; m < M; m++)
                        o[m][i] = mad(sub_group_broadcast(p[m], n), x, o[m][i]);
                }
        }
    }
    UNROLL for (int m = 0; m < M; m++) {
        if (first + m >= q_length) break;
        const float inverse = 1.0f / sub_group_reduce_add(total[m]);
        UNROLL for (int i = 0; i < PARTS; i++)
            intel_sub_group_block_write_us((__global ushort*)(out + (first + m) * D + i * 16),
                                           as_ushort(convert_half(o[m][i] * inverse)));
    }
}
