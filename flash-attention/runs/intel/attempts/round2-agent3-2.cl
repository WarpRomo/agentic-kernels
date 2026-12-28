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
// v3 reads K and V 512 bytes per request instead of 32. With so few rows of Q per sub-group,
// each number read is used only M times, so the sheer count of requests held the math back.
//
// v4 packs K a block at a time, because on short inputs that step took a good part of the time.
//
// v5, for heads of 128: Q and the output don't both fit in registers with more than 5 rows, so they
// take turns. All scores of 256 tokens come first, with only Q in registers; then all outputs of
// those tokens, with only the output in registers. The one that waits, and the scores, go to
// private memory. More rows means each number of K and V that is read gets used more often.
//
// ROWS 64:7 128:9
// Build options: -DD=64 or 128, -DM=<rows of Q per sub-group>, -DCAUSAL=0 or 1
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

#define PARTS (D / 16)
#define TAKE_TURNS (D == 128)
#define CHUNK (TAKE_TURNS ? 16 : 1)  // tiles of 16 tokens per turn
#define LIMIT 1e6f
#define READ(p) as_half(intel_sub_group_block_read_us((const __global ushort*)(p)))
// 16 neighbouring registers' worth (512 bytes) in a single memory request
#define READ16(p) as_half16(intel_sub_group_block_read_us16((const __global ushort*)(p)))
// Every loop over registers must unroll: an index only known at run time would push them to memory.
#define UNROLL __attribute__((opencl_unroll_hint))
#define LANES __attribute__((intel_reqd_sub_group_size(16)))

// K [heads, length, D] -> [heads, length / 16, D, 16]. Rows past the end become zeros.
// The launch has one work-item per number. That's far more threads than the job needs, so in each
// group of 64 channels x 16 rows, one sub-group turns the whole block and the others stop at once.
__attribute__((reqd_work_group_size(64, 16, 1), intel_reqd_sub_group_size(32)))
__kernel void pack(__global const half* k, __global half* packed, int length) {
    if (get_sub_group_id() != 0) return;
    const int padded = get_global_size(1);
    const long head = get_global_id(2);
    const int first_c = get_group_id(0) * 64, first_row = get_group_id(1) * 16;
    // Each lane turns a piece of 4 rows x 8 channels.
    const int lane = get_sub_group_local_id();
    const int c = first_c + (lane >> 2) * 8, r = (lane & 3) * 4;
    __global const half* from = k + (head * length + first_row + r) * D + c;
    __global half* to = packed + (head * padded + first_row) * D + c * 16 + r;

    ushort8 rows[4];
    UNROLL for (int n = 0; n < 4; n++)
        rows[n] = first_row + r + n < length ? *(__global const ushort8*)(from + n * D) : (ushort8)(0);
    UNROLL for (int j = 0; j < 8; j++)
        *(__global ushort4*)(to + j * 16) = (ushort4)(rows[0][j], rows[1][j], rows[2][j], rows[3][j]);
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

    // The first CHUNK entries hold scores, the last PARTS the output while Q has the registers.
    // They share one array, indexed at run time, so that the compiler leaves it in memory.
    float saved[CHUNK + PARTS][M];
    half q[M][PARTS];
    float o[M][PARTS], total[M], top[M];
    UNROLL for (int m = 0; m < M; m++) {
        total[m] = 0;
        top[m] = -INFINITY;
        UNROLL for (int i = 0; i < PARTS; i++) {
            o[m][i] = 0;
        }
    }

    const int end = CAUSAL ? min(first + M, kv_length) : kv_length;
    for (int chunk = 0; chunk < end; chunk += CHUNK * 16) {
        const int chunk_end = min(chunk + CHUNK * 16, end);
        // Turn 1: Q in registers. Without turns it's read once and stays.
        if (TAKE_TURNS || chunk == 0)
            UNROLL for (int m = 0; m < M; m++)
                UNROLL for (int i = 0; i < PARTS; i++) {
                    if (TAKE_TURNS) saved[CHUNK + i][m] = o[m][i];
                    q[m][i] = first + m < q_length ? READ(q_rows + (first + m) * D + i * 16) : 0;
                }
        for (int t = chunk; t < chunk_end; t += 16) {
            float s[M];
            UNROLL for (int m = 0; m < M; m++) s[m] = 0;
            __global const half* tile = packed + t * D;
            UNROLL for (int i = 0; i < PARTS; i++) {
                const half16 block = READ16(tile + i * 256);
                UNROLL for (int j = 0; j < 16; j++) {
                    const float k = convert_float(block[j]);
                    UNROLL for (int m = 0; m < M; m++)
                        s[m] = mad(convert_float(sub_group_broadcast(q[m][i], j)), k, s[m]);
                }
            }
            UNROLL for (int m = 0; m < M; m++) saved[TAKE_TURNS ? (t - chunk) / 16 : 0][m] = s[m];
        }

        // Turn 2: the output in registers.
        if (TAKE_TURNS)
            UNROLL for (int m = 0; m < M; m++)
                UNROLL for (int i = 0; i < PARTS; i++) o[m][i] = saved[CHUNK + i][m];
        for (int t = chunk; t < chunk_end; t += 16) {
            float s[M];
            UNROLL for (int m = 0; m < M; m++) s[m] = saved[TAKE_TURNS ? (t - chunk) / 16 : 0][m];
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
                // One request holds two rows of V if D is 128, four if D is 64.
                UNROLL for (int b = 0; b < PARTS; b++) {
                    const half16 block = READ16(v + t * D + b * 256);
                    UNROLL for (int j = 0; j < 16; j++) {
                        const int n = (b * 16 + j) / PARTS, i = (b * 16 + j) % PARTS;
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
    }
    UNROLL for (int m = 0; m < M; m++) {
        if (first + m >= q_length) break;
        const float inverse = 1.0f / sub_group_reduce_add(total[m]);
        UNROLL for (int i = 0; i < PARTS; i++)
            intel_sub_group_block_write_us((__global ushort*)(out + (first + m) * D + i * 16),
                                           as_ushort(convert_half(o[m][i] * inverse)));
    }
}
