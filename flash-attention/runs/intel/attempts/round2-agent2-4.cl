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
// Q stays in registers as FP16. K and V arrive 256 bytes per message, so threads send and wait
// less, and `pack` turns K in whole blocks instead of one number at a time, which matters most
// for short inputs.
//
// K, V and the sums for the output are handled as pairs: each lane gets two neighbouring channels
// in one 32-bit word. The aim is cheaper widening to FP32, because the FP16 numbers are already
// spaced like FP32 ones.
//
// Build options: -DD=64 or 128, -DM=<rows of Q per sub-group>, -DCAUSAL=0 or 1
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

#define PARTS (D / 16)
#define LIMIT 1e6f
#define READ(p) as_half(intel_sub_group_block_read_us((const __global ushort*)(p)))
// Two FP16 numbers per lane.
#define READ_PAIR(p) as_half2(intel_sub_group_block_read((const __global uint*)(p)))
// Four neighbouring blocks of 16 pairs in one 256-byte message, instead of four messages.
#define READ_PAIRS4(p, to) \
    vstore4(intel_sub_group_block_read4((const __global uint*)(p)), 0, (uint*)(to))
#define LANES __attribute__((intel_reqd_sub_group_size(16)))

// K [heads, length, D] -> [heads, length / 16, D / 2, 16, 2]. Rows past the end become zeros.
//
// Each work-group turns one block of 16 rows by 64 channels. One sub-group does all of it: each
// lane moves two neighbouring channels of all 16 rows, 4 bytes at a time. In `packed` the 16
// rows of such a pair sit side by side, so each lane stores one whole piece. The other
// sub-groups have nothing to do and stop at once. 32 lanes, so that there are few of them.
__attribute__((intel_reqd_sub_group_size(32), reqd_work_group_size(64, 16, 1)))
__kernel void pack(__global const half* k, __global half* packed, int length) {
    if (get_sub_group_id() != 0) return;
    const int c = get_group_id(0) * 64 + get_sub_group_local_id() * 2;
    const int row = get_group_id(1) * 16, head = get_group_id(2);
    const int padded = get_global_size(1);
    __global const half* from = k + ((long)head * length + row) * D + c;
    __global half* to = packed + ((long)head * padded + row) * D + c * 16;
    uint pairs[16];
    __attribute__((opencl_unroll_hint)) for (int r = 0; r < 16; r++)
        pairs[r] = row + r < length ? *(__global const uint*)(from + r * D) : 0;
    vstore16(vload16(0, pairs), 0, (__global uint*)to);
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

    half q[M][PARTS];
    // o[m][2 * i] holds the even channels of 32 neighbours, and o[m][2 * i + 1] the odd ones.
    float o[M][PARTS], total[M], top[M];
    __attribute__((opencl_unroll_hint)) for (int m = 0; m < M; m++) {
        total[m] = 0;
        top[m] = -INFINITY;
        __attribute__((opencl_unroll_hint)) for (int i = 0; i < PARTS; i++) {
            q[m][i] = first + m < q_length ? READ(q_rows + (first + m) * D + i * 16) : 0;
            o[m][i] = 0;
        }
    }

    const int end = CAUSAL ? min(first + M, kv_length) : kv_length;
    for (int t = 0; t < end; t += 16) {
        float s[M];
        __attribute__((opencl_unroll_hint)) for (int m = 0; m < M; m++) s[m] = 0;
        __global const half* tile = packed + t * D;
        __attribute__((opencl_unroll_hint)) for (int i = 0; i < PARTS; i++) {
            // Widen 16 channels of Q at once, instead of one number before every multiply.
            float wide[M];
            __attribute__((opencl_unroll_hint)) for (int m = 0; m < M; m++)
                wide[m] = convert_float(q[m][i]);
            __attribute__((opencl_unroll_hint)) for (int c = 0; c < 16; c += 8) {
                half2 pairs[4];
                READ_PAIRS4(tile + (i * 16 + c) * 16, pairs);
                __attribute__((opencl_unroll_hint)) for (int j = 0; j < 8; j++) {
                    const float k = convert_float(j % 2 ? pairs[j / 2].y : pairs[j / 2].x);
                    __attribute__((opencl_unroll_hint)) for (int m = 0; m < M; m++)
                        s[m] = mad(sub_group_broadcast(wide[m], c + j), k, s[m]);
                }
            }
        }

        const bool all_visible = t + 16 <= (CAUSAL ? min(first + 1, kv_length) : kv_length);
        float p[M];
        int fits = 1;
        __attribute__((opencl_unroll_hint)) for (int m = 0; m < M; m++) {
            p[m] = native_exp2(mad(s[m], scale, -top[m]));
            if (!all_visible && t + lane >= (CAUSAL ? min(first + m + 1, kv_length) : kv_length)) p[m] = 0;
            fits &= !(p[m] > LIMIT);
        }
        if (sub_group_any(!fits)) {  // rare: move the reference up and redo
            for (int m = 0; m < M; m++) {
                const bool visible =
                    t + lane < (CAUSAL ? min(first + m + 1, kv_length) : kv_length);
                const float best =
                    fmax(top[m], sub_group_reduce_max(visible ? s[m] * scale : -INFINITY));
                const float shrink = native_exp2(top[m] - best);
                top[m] = best;
                total[m] *= shrink;
                for (int i = 0; i < PARTS; i++) o[m][i] *= shrink;
                p[m] = visible ? native_exp2(mad(s[m], scale, -best)) : 0;
            }
        }
        __attribute__((opencl_unroll_hint)) for (int m = 0; m < M; m++) total[m] += p[m];

        if (t + 16 <= kv_length) {
            // One read is a whole row of V with D = 128, and two rows with D = 64.
            __attribute__((opencl_unroll_hint)) for (int b = 0; b < 16 * PARTS; b += 8) {
                half2 pairs[4];
                READ_PAIRS4(v + t * D + b * 16, pairs);
                __attribute__((opencl_unroll_hint)) for (int j = 0; j < 8; j++) {
                    const int n = (b + j) / PARTS, i = (b + j) % PARTS;
                    const float x = convert_float(j % 2 ? pairs[j / 2].y : pairs[j / 2].x);
                    __attribute__((opencl_unroll_hint)) for (int m = 0; m < M; m++)
                        o[m][i] = mad(sub_group_broadcast(p[m], n), x, o[m][i]);
                }
            }
        } else {
            for (int n = 0; n < kv_length - t; n++)
                for (int i = 0; i < PARTS; i += 2) {
                    const float2 x = convert_float2(READ_PAIR(v + (t + n) * D + i * 16));
                    for (int m = 0; m < M; m++) {
                        const float weight = sub_group_broadcast(p[m], n);
                        o[m][i] = mad(weight, x.x, o[m][i]);
                        o[m][i + 1] = mad(weight, x.y, o[m][i + 1]);
                    }
                }
        }
    }
    for (int m = 0; m < M && first + m < q_length; m++) {
        const float inverse = 1.0f / sub_group_reduce_add(total[m]);
        for (int i = 0; i < PARTS; i += 2) {
            const half2 pair = convert_half2((float2)(o[m][i], o[m][i + 1]) * inverse);
            intel_sub_group_block_write((__global uint*)(out + (first + m) * D + i * 16),
                                        as_uint(pair));
        }
    }
}
