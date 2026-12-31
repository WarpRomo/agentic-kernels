// Flash Attention for Intel GPUs without matrix units: a register-blocked matrix product.
//
// `pack` runs once before `attention` and hands it K in a buffer of [heads, padded, D], where
// `padded` is the length rounded up to 16. It turns every 16 rows of K on their side:
// [heads, padded / 16, D, 16], so one register holds one channel of 16 keys.
//
// `attention` runs in groups of 16 lanes, which form one sub-group. Each group owns M rows of Q of one
// head. The next line sets M for heads of 64 and 128 channels.
// ROWS 64:10 128:8
// More rows would still fit, but a thread with full registers runs its multiply-adds slower.
//
// A group walks over K and V once, 16 rows at a time. The scores and the sums of its M rows stay in
// registers, so every value it loads is used M times. Q is read again for every 16 keys.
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

// The multiply-adds are written as blocks of assembly, one instruction each, on whole vectors: then
// the compiler has few values to place and adds no copies between them.
// sum[register] += x[lane] * y[register]
#define MAD(sum, x, y) "mad (M1_NM, 16) %0(" sum ",0)<1> %1(" x ")<0;1,0> %2(" y ",0)<1;1,0> %0(" sum ",0)<1;1,0>\n"

// One key channel, times the same channel of each row of Q.
#define ONE(sum, x, at, c) MAD(sum, x "," at, c)
#define ROW0(c, at) ONE("0", "0", at, c)
#if M > 1
#define ROW1(c, at) ONE("2", "2", at, c)
#else
#define ROW1(c, at)
#endif
#if M > 2
#define ROW2(c, at) ONE("4", "4", at, c)
#else
#define ROW2(c, at)
#endif
#if M > 3
#define ROW3(c, at) ONE("6", "6", at, c)
#else
#define ROW3(c, at)
#endif
#if M > 4
#define ROW4(c, at) ONE("8", "8", at, c)
#else
#define ROW4(c, at)
#endif
#if M > 5
#define ROW5(c, at) ONE("10", "10", at, c)
#else
#define ROW5(c, at)
#endif
#if M > 6
#define ROW6(c, at) ONE("12", "12", at, c)
#else
#define ROW6(c, at)
#endif
#if M > 7
#define ROW7(c, at) ONE("14", "14", at, c)
#else
#define ROW7(c, at)
#endif
#if M > 8
#define ROW8(c, at) ONE("16", "16", at, c)
#else
#define ROW8(c, at)
#endif
#if M > 9
#define ROW9(c, at) ONE("18", "18", at, c)
#else
#define ROW9(c, at)
#endif
#if M > 10
#define ROW10(c, at) ONE("20", "20", at, c)
#else
#define ROW10(c, at)
#endif
#if M > 11
#define ROW11(c, at) ONE("22", "22", at, c)
#else
#define ROW11(c, at)
#endif
#if M > 12
#define ROW12(c, at) ONE("24", "24", at, c)
#else
#define ROW12(c, at)
#endif
#if M > 13
#define ROW13(c, at) ONE("26", "26", at, c)
#else
#define ROW13(c, at)
#endif
#if M > 14
#define ROW14(c, at) ONE("28", "28", at, c)
#else
#define ROW14(c, at)
#endif
#if M > 15
#define ROW15(c, at) ONE("30", "30", at, c)
#else
#define ROW15(c, at)
#endif
#define ROWS(c, at) \
    ROW0(c, at) ROW1(c, at) ROW2(c, at) ROW3(c, at) ROW4(c, at) ROW5(c, at) ROW6(c, at) ROW7(c, at) \
    ROW8(c, at) ROW9(c, at) ROW10(c, at) ROW11(c, at) ROW12(c, at) ROW13(c, at) ROW14(c, at) ROW15(c, at)

// step(i, at) for each of the 16 lanes i
#define EIGHT(step, from, reg)                                                                    \
    step(from + 0, reg ",0") step(from + 1, reg ",1") step(from + 2, reg ",2")                    \
    step(from + 3, reg ",3") step(from + 4, reg ",4") step(from + 5, reg ",5")                    \
    step(from + 6, reg ",6") step(from + 7, reg ",7")

#define UP0(c, at) ONE("0", "1", at, c)
#if M > 1
#define UP1(c, at) ONE("2", "3", at, c)
#else
#define UP1(c, at)
#endif
#if M > 2
#define UP2(c, at) ONE("4", "5", at, c)
#else
#define UP2(c, at)
#endif
#if M > 3
#define UP3(c, at) ONE("6", "7", at, c)
#else
#define UP3(c, at)
#endif
#if M > 4
#define UP4(c, at) ONE("8", "9", at, c)
#else
#define UP4(c, at)
#endif
#if M > 5
#define UP5(c, at) ONE("10", "11", at, c)
#else
#define UP5(c, at)
#endif
#if M > 6
#define UP6(c, at) ONE("12", "13", at, c)
#else
#define UP6(c, at)
#endif
#if M > 7
#define UP7(c, at) ONE("14", "15", at, c)
#else
#define UP7(c, at)
#endif
#if M > 8
#define UP8(c, at) ONE("16", "17", at, c)
#else
#define UP8(c, at)
#endif
#if M > 9
#define UP9(c, at) ONE("18", "19", at, c)
#else
#define UP9(c, at)
#endif
#if M > 10
#define UP10(c, at) ONE("20", "21", at, c)
#else
#define UP10(c, at)
#endif
#if M > 11
#define UP11(c, at) ONE("22", "23", at, c)
#else
#define UP11(c, at)
#endif
#if M > 12
#define UP12(c, at) ONE("24", "25", at, c)
#else
#define UP12(c, at)
#endif
#if M > 13
#define UP13(c, at) ONE("26", "27", at, c)
#else
#define UP13(c, at)
#endif
#if M > 14
#define UP14(c, at) ONE("28", "29", at, c)
#else
#define UP14(c, at)
#endif
#if M > 15
#define UP15(c, at) ONE("30", "31", at, c)
#else
#define UP15(c, at)
#endif
#define UPS(c, at) \
    UP0(c, at) UP1(c, at) UP2(c, at) UP3(c, at) UP4(c, at) UP5(c, at) UP6(c, at) UP7(c, at) \
    UP8(c, at) UP9(c, at) UP10(c, at) UP11(c, at) UP12(c, at) UP13(c, at) UP14(c, at) UP15(c, at)
#define ALL8(rows) rows("0", "0") rows("2", "1") rows("4", "2") rows("6", "3") rows("8", "4") rows("10", "5") rows("12", "6") rows("14", "7")

#if M > 8
#define SCORES float16
#else
#define SCORES float8
#endif

half8 load8(__global const half* p) {
    return as_half8(intel_sub_group_block_read_us8((__global const ushort*)p));
}

// One row of Q or V: every lane gets each 16th channel.
#if D == 128
#define ROW half8
#define SUMS float8
#define widen_row convert_float8
#define PARTS_MAD(at) MAD("0", at, "0") MAD("2", at, "2") MAD("4", at, "4") MAD("6", at, "6") MAD("8", at, "8") MAD("10", at, "10") MAD("12", at, "12") MAD("14", at, "14")
#define load_row load8
#else
#define ROW half4
#define SUMS float4
#define widen_row convert_float4
#define PARTS_MAD(at) MAD("0", at, "0") MAD("2", at, "2") MAD("4", at, "4") MAD("6", at, "6")
half4 load_row(__global const half* p) {
    return as_half4(intel_sub_group_block_read_us4((__global const ushort*)p));
}
#endif

// Starting a thread that does nothing costs next to nothing here, scattered loads and stores cost a lot.
// So one sub-group turns 16 whole keys on their side with block loads and stores, and the others leave.
__attribute__((reqd_work_group_size(16, 16, 1), intel_reqd_sub_group_size(16))) __kernel void pack(
    __global const half* k, __global half* packed, int length) {
    if (get_group_id(0) != 0 || get_sub_group_id() != 0) return;
    const int lane = get_sub_group_local_id(), block = get_group_id(1) * 16;
    const int padded = get_global_size(1);
    const long head = get_group_id(2);
    __global const half* from = k + (head * length + block) * D;
    __global half* to = packed + (head * padded + block) * D;

    ushort x[PARTS][16];
    UNROLL for (int i = 0; i < 16; i++) {
        ROW row = 0;  // rows past the end are zeros
        if (block + i < length) row = load_row(from + i * D);
        UNROLL for (int p = 0; p < PARTS; p++) x[p][i] = as_ushort(row[p]);
    }
    UNROLL for (int p = 0; p < PARTS; p++) {
        // Transpose 16 x 16: swap the off-diagonal quarters, then the same inside each quarter.
        UNROLL for (int step = 8; step > 0; step /= 2) {
            UNROLL for (int i = 0; i < 16; i++) {
                if (i & step) continue;
                const ushort a = x[p][i], b = x[p][i + step];
                // All lanes must take part in a shuffle, so both come before the choice.
                const ushort up = intel_sub_group_shuffle_up(b, b, (uint)step);
                const ushort down = intel_sub_group_shuffle_down(a, a, (uint)step);
                x[p][i] = lane & step ? up : a;
                x[p][i + step] = lane & step ? b : down;
            }
        }
        UNROLL for (int i = 0; i < 16; i += 8) {
            const ushort8 y = (ushort8)(x[p][i], x[p][i + 1], x[p][i + 2], x[p][i + 3], x[p][i + 4],
                                        x[p][i + 5], x[p][i + 6], x[p][i + 7]);
            intel_sub_group_block_write_us8((__global ushort*)(to + (p * 16 + i) * 16), y);
        }
    }
}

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
    SUMS sum[M];
    float total[M], top[M];
    UNROLL for (int m = 0; m < M; m++) {
        sum[m] = 0;
        total[m] = 0;
        top[m] = 0;
    }

    const int last_row = min(first_row + M, q_length) - 1;
    const int end = CAUSAL ? min(last_row + 1, kv_length) : kv_length;
    for (int t = 0; t < end; t += 16) {
        // 64-bit sums take several instructions here, so there is one per 16 rows, not one per load.
        __global const half *k_block = k + (long)t * D, *v_block = v + (long)t * D;
        const int last = kv_length - 1 - t;
        // Q is read again for every 16 keys, which leaves its registers to more rows. t >> 30 is 0, as
        // no length gets there. The compiler doesn't know, else it would keep Q in registers after all.
        __global const half* q_block = q_head + (t >> 30);

        // Scores of M rows with 16 keys, one key per lane.
        SCORES s = 0;
        half2 q[M];
        UNROLL for (int p = 0; p < PARTS; p++) {
            SCORES wide;
            UNROLL for (int m = 0; m < M; m++) {
                const int row = min(first_row + m, q_length - 1);
                // 32 channels per load. Each load needs a 64-bit address, which takes several instructions.
                if (p % 2 == 0)
                    q[m] = as_half2(intel_sub_group_block_read_us2(
                        (__global const ushort*)(q_block + (long)row * D + p * 16)));
                wide[m] = convert_float(q[m][p % 2]);
            }
            float8 keys = convert_float8(load8(k_block + p * 16 * 16));
            __asm__(ALL8(ROWS) : "+rw"(s) : "rw"(wide), "rw"(keys));
            keys = convert_float8(load8(k_block + (p * 16 + 8) * 16));
            __asm__(ALL8(UPS) : "+rw"(s) : "rw"(wide), "rw"(keys));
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
                sum[m] *= shrink;
            }
        }
        UNROLL for (int m = 0; m < M; m++) {
            s[m] = exp2(s[m]);
            total[m] += s[m];
        }

        // Add 16 rows of V, times their weights. Rows past the end have no weight: read the last one.
#define STEP(i, at)                                                                               \
    {                                                                                             \
        const SUMS x = widen_row(load_row(v_block + min(i, last) * D));                           \
        UNROLL for (int m = 0; m < M; m++) {                                                      \
            const float weight = s[m];                                                            \
            __asm__(PARTS_MAD(at) : "+rw"(sum[m]) : "rw"(weight), "rw"(x));                       \
        }                                                                                         \
    }
        EIGHT(STEP, 0, "0")
        EIGHT(STEP, 8, "1")
#undef STEP
    }

    UNROLL for (int m = 0; m < M; m++) {
        const int row = min(first_row + m, q_length - 1);
        const float share = 1 / sub_group_reduce_add(total[m]);
        UNROLL for (int p = 0; p < PARTS; p++)
            intel_sub_group_block_write_us((__global ushort*)(out + (long)row * D + p * 16),
                                           as_ushort(convert_half(sum[m][p] * share)));
    }
}
