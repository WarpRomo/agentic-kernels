// Flash Attention for Intel GPUs without matrix units: a register-blocked matrix product.
//
// `pack` runs once before `attention` and hands it K in a buffer of [heads, padded, D], where
// `padded` is the length rounded up to 16. It turns every 16 rows of K on their side:
// [heads, padded / 16, D, 16], so one register holds one channel of 16 keys.
//
// `attention` runs in groups of 16 lanes, which form one sub-group. Each group owns M rows of Q of one
// head. The next line sets M for heads of 64 and 128 channels.
// ROWS 64:12 128:6
// This is v4 with 12 rows instead of 10 for 64 channels. A plain sweep over 4 to 14 rows found that, not an
// agent. 14 rows no longer fit in the registers, and for 128 channels 7 is the most that does.
//
// A group walks over K and V once, 16 rows at a time. Q, the scores and the sums of its M rows stay in
// registers, so every value it loads is used M times.
//
// With a causal mask and 128 channels, a group takes 8 rows instead (WIDE below). 8 divides 16, so no
// group needs a block of keys for only a few of its rows. To make room for them, Q is read again for
// every 16 keys. The groups are counted for M rows, so some are left over, and they leave at once.
//
// Inputs and outputs are FP16. All sums are 32-bit.
//
// Build options: -DD=64 or 128, -DM=<rows of Q per group>, -DCAUSAL=0 or 1
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

// M <= 8, or there would be too few groups.
#if CAUSAL && D == 128 && M <= 8
#define WIDE 1
#undef M
#define M 8
#else
#define WIDE 0
#endif

#define UNROLL __attribute__((opencl_unroll_hint(128)))
#define PARTS (D / 16)  // registers (of 16 channels) per row
#define HEADROOM 60.0f  // a weight may reach 2^60 before the sums are scaled down

// sum += x[lane `at`] * y, as one instruction. `at` is "register, float" of x. Written with
// sub_group_broadcast, the compiler first copies the broadcast value to a register of its own.
#define ADD_PRODUCT(sum, x, at, y)                                                                \
    __asm__("mad (M1_NM, 16) %0(0,0)<1> %1(" at ")<0;1,0> %2(0,0)<1;1,0> %0(0,0)<1;1,0>"          \
            : "+rw"(sum)                                                                          \
            : "rw"(x), "rw"(y))

// step(i, at) for each of the 16 lanes i
#define EIGHT(step, from, reg)                                                                    \
    step(from + 0, reg ",0") step(from + 1, reg ",1") step(from + 2, reg ",2")                    \
    step(from + 3, reg ",3") step(from + 4, reg ",4") step(from + 5, reg ",5")                    \
    step(from + 6, reg ",6") step(from + 7, reg ",7")

#if WIDE
// The same for whole blocks: one assembly statement for 64 multiply-adds on vectors of 8 values per lane.
// With this many registers in use, that was faster than single statements.
// A value takes two registers, so value i of a vector starts at register 2 i.
#define MAD(sum, x, y)                                                                            \
    "mad (M1_NM, 16) %0(" sum ",0)<1> %1(" x ")<0;1,0> %2(" y ",0)<1;1,0> %0(" sum ",0)<1;1,0>\n"

// sum[p] += x[lane `at`] * y[p] for all 8 p
#define ADD_ROW(sum, x, at, y)                                                                    \
    __asm__(MAD("0", at, "0") MAD("2", at, "2") MAD("4", at, "4") MAD("6", at, "6")               \
            MAD("8", at, "8") MAD("10", at, "10") MAD("12", at, "12") MAD("14", at, "14")         \
            : "+rw"(sum)                                                                          \
            : "rw"(x), "rw"(y))

// One channel: s[m] += wide[m][lane] * keys[channel] for all 8 rows m
#define LOW(key, lane)                                                                            \
    MAD("0", "0," lane, key) MAD("2", "2," lane, key) MAD("4", "4," lane, key)                    \
    MAD("6", "6," lane, key) MAD("8", "8," lane, key) MAD("10", "10," lane, key)                  \
    MAD("12", "12," lane, key) MAD("14", "14," lane, key)
// The same for lanes 8 to 15 of `wide`, which are in the second register of each value.
#define HIGH(key, lane)                                                                           \
    MAD("0", "1," lane, key) MAD("2", "3," lane, key) MAD("4", "5," lane, key)                    \
    MAD("6", "7," lane, key) MAD("8", "9," lane, key) MAD("10", "11," lane, key)                  \
    MAD("12", "13," lane, key) MAD("14", "15," lane, key)
#define ADD_CHANNELS(half_of, s, wide, keys)                                                      \
    __asm__(half_of("0", "0") half_of("2", "1") half_of("4", "2") half_of("6", "3")               \
            half_of("8", "4") half_of("10", "5") half_of("12", "6") half_of("14", "7")            \
            : "+rw"(s)                                                                            \
            : "rw"(wide), "rw"(keys))
#endif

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
    if (first_row >= q_length) return;  // a group left over
    const long head = get_group_id(1);
    const int padded = (kv_length + 15) & ~15;
    __global const half* q_head = q_all + head * q_length * D;
    __global const half* k = packed_all + head * padded * D;
    __global const half* v = v_all + head * kv_length * D;
    __global half* out = out_all + head * q_length * D;

    // The last group may have fewer than M rows left. It then repeats the last row.
    float total[M], top[M];
#if WIDE
    float8 sum[M];
#else
    half q[M][PARTS];
    float sum[M][PARTS];
#endif
    UNROLL for (int m = 0; m < M; m++) {
#if !WIDE
        const ROW x = load_row(q_head + (long)min(first_row + m, q_length - 1) * D);
        UNROLL for (int p = 0; p < PARTS; p++) q[m][p] = x[p];
#endif
        UNROLL for (int p = 0; p < PARTS; p++) sum[m][p] = 0;
        total[m] = 0;
        top[m] = 0;
    }

    const int last_row = min(first_row + M, q_length) - 1;
    const int end = CAUSAL ? min(last_row + 1, kv_length) : kv_length;
    for (int t = 0; t < end; t += 16) {
        // 64-bit sums take several instructions here, so there is one per 16 rows, not one per load.
        __global const half *k_block = k + (long)t * D, *v_block = v + (long)t * D;
        const int last = kv_length - 1 - t;

        // Scores of M rows with 16 keys, one key per lane.
#if WIDE
        // t >> 30 is 0, as no length gets there. The compiler doesn't know, else it would load all of Q
        // once, before the loop, and run out of registers.
        __global const half* q_block = q_head + (t >> 30);
        float8 s = 0;
        half2 q[M];
        UNROLL for (int p = 0; p < PARTS; p++) {
            float8 wide;
            UNROLL for (int m = 0; m < M; m++) {
                // 32 channels per load: each load needs a 64-bit address, which takes several instructions.
                const int row = min(first_row + m, q_length - 1);
                if (p % 2 == 0)
                    q[m] = as_half2(intel_sub_group_block_read_us2(
                        (__global const ushort*)(q_block + (long)row * D + p * 16)));
                wide[m] = convert_float(q[m][p % 2]);
            }
            float8 keys = convert_float8(load8(k_block + p * 16 * 16));
            ADD_CHANNELS(LOW, s, wide, keys);
            keys = convert_float8(load8(k_block + (p * 16 + 8) * 16));
            ADD_CHANNELS(HIGH, s, wide, keys);
        }
#else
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
            half8 keys;
#define STEP(c, at)                                                                               \
    {                                                                                             \
        const float key = convert_float(keys[(c) & 7]);                                           \
        UNROLL for (int m = 0; m < M; m++) ADD_PRODUCT(s[m], wide[m], at, key);                   \
    }
            keys = load8(k_block + p * 16 * 16);
            EIGHT(STEP, 0, "0")
            keys = load8(k_block + (p * 16 + 8) * 16);
            EIGHT(STEP, 8, "1")
#undef STEP
        }
#endif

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

        // Add 16 rows of V, times their weights. Rows past the end have no weight. They count as zeros and
        // not as some row that is there, because no weight times an infinity is NaN.
#if WIDE
#define STEP(i, at)                                                                               \
    {                                                                                             \
        const float8 x = convert_float8(READ_ROW(i));                                            \
        UNROLL for (int m = 0; m < M; m++) {                                                      \
            const float weight = s[m];                                                            \
            ADD_ROW(sum[m], weight, at, x);                                                       \
        }                                                                                         \
    }
#else
#define STEP(i, at)                                                                               \
    {                                                                                             \
        const ROW x = READ_ROW(i);                                                                \
        UNROLL for (int p = 0; p < PARTS; p++) {                                                  \
            const float value = convert_float(x[p]);                                              \
            UNROLL for (int m = 0; m < M; m++) ADD_PRODUCT(sum[m][p], s[m], at, value);           \
        }                                                                                         \
    }
#endif
        if (last >= 15) {
#define READ_ROW(i) load_row(v_block + (i) * D)
            EIGHT(STEP, 0, "0")
            EIGHT(STEP, 8, "1")
#undef READ_ROW
        } else {
#define READ_ROW(i) ((i) > last ? (ROW)(0) : load_row(v_block + (i) * D))
            EIGHT(STEP, 0, "0")
            EIGHT(STEP, 8, "1")
#undef READ_ROW
        }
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
