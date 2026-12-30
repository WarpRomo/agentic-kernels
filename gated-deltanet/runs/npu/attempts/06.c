#include <npunlock/npu3720_kernel.h>
// Gated DeltaNet on Intel's NPU, 8 tokens at a time, in vectors of 8 FP16 numbers.
//
// One core takes one head and up to 128 tokens, and every launch runs 4 cores.
//   first:   state [128][128] FP32, then q and k [128][128] FP16
//   second:  tokens in use, 15 zeros, decay [128], beta [128], all FP32, then v [128][128] FP16
//   out:     the new state [128][128] FP32, then the output [128][128] FP16. 32 KB after that are free.
//
// Within a block of 8 tokens, the state before token t is the block's first state, faded, plus the
// corrections of the block's earlier tokens. So the big state is read once and written once per block, and
// what the tokens of a block do to each other goes through the 8x8 products of their keys and queries.
//
// FP16 does twice the numbers per instruction. What keeps it accurate:
//   - The state and v are multiplied by one power of 2 per launch, which brings the largest number to 64..128.
//     The method is linear in them, so this is exact, and nothing gets too large or too small.
//   - Sums over the 128 channels are made of 8 short sums, so rounding errors don't pile up.
//   - A block's 8 corrections are summed before they are added to the much larger state.
#define D 128
#define B 8       // tokens per block
#define GROUP 16  // rows per short sum
#define EACH(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7)
typedef __fp16 h8 __attribute__((vector_size(16)));
typedef int i4 __attribute__((vector_size(16)));
typedef short s8 __attribute__((vector_size(16)));
typedef union { float f; unsigned u; } bits32;
#define SPLAT(x) ((h8){(x), (x), (x), (x), (x), (x), (x), (x)})

// The power of 2 that brings the largest number of the state and v to 64..128. Without their sign, floats are
// ordered like integers, so the largest is found with integer vectors.
static __attribute__((noinline)) float find_scale(const float *state, const __fp16 *v, int tokens) {
    const i4 *s = (const i4 *)state;
    i4 m = {0, 0, 0, 0};
    for (int i = 0; i < D * D / 4; i++) {
        const i4 x = s[i] & (i4){0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff};
        const i4 more = x > m;
        m = (x & more) | (m & ~more);
    }
    const s8 *w = (const s8 *)v;
    s8 h = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int i = 0; i < tokens * D / 8; i++) {
        const s8 x = w[i] & (s8){0x7fff, 0x7fff, 0x7fff, 0x7fff, 0x7fff, 0x7fff, 0x7fff, 0x7fff};
        const s8 more = x > h;
        h = (x & more) | (h & ~more);
    }
    bits32 top;
    top.u = 0;
    for (int i = 0; i < 4; i++) top.u = (unsigned)m[i] > top.u ? (unsigned)m[i] : top.u;
    union { short s; __fp16 h; } one;
    for (int i = 0; i < 8; i++) {
        one.s = h[i];
        const float x = (float)one.h;
        if (x > top.f) top.f = x;
    }
    int power = 6 - ((int)(top.u >> 23) - 127);
    if (power > 14) power = 14;  // the power and its inverse have to be normal FP16 numbers
    if (power < -14) power = -14;
    top.u = (unsigned)(power + 127) << 23;
    return top.f;
}

// Copies the block's keys and queries. wide: [128 channels][8 tokens of k, then 8 of q], each number repeated
// 8 times, so that the loops over the state only need plain loads. keys: [128 channels][8 tokens], once.
// The missing tokens of a short last block get zeros, which change nothing.
static __attribute__((noinline)) void gather(h8 *wide, __fp16 *keys, const __fp16 *k, const __fp16 *q, int n) {
    for (int t = 0; t < n; t++, k += D, q += D)
        for (int r = 0; r < D; r++) {
            const __fp16 x = k[r], y = q[r];
            keys[r * B + t] = x;
            wide[r * 2 * B + t] = SPLAT(x);
            wide[r * 2 * B + B + t] = SPLAT(y);
        }
    for (int t = n; t < B; t++)
        for (int r = 0; r < D; r++) {
            keys[r * B + t] = 0;
            wide[r * 2 * B + t] = SPLAT(0);
            wide[r * 2 * B + B + t] = SPLAT(0);
        }
}

// The products of the block's 8 keys (sums[0..7]) and 8 queries (sums[8..15]) with 8 columns of a matrix of 128
// rows: the state, or the block's keys. The short sums stay in registers, the totals in memory.
static __attribute__((noinline)) void recall(h8 *sums, const h8 *w, const h8 *s, int stride) {
    for (int t = 0; t < 2 * B; t++) sums[t] = SPLAT(0);
    for (int g = 0; g < D / GROUP; g++) {
        h8 a[B], b[B];
#define ZERO(t) a[t] = SPLAT(0), b[t] = SPLAT(0);
        EACH(ZERO)
        for (int r = 0; r < GROUP; r++, w += 2 * B, s += stride) {
            const h8 x = *s;
#define READ(t) a[t] += w[t] * x, b[t] += w[B + t] * x;
            EACH(READ)
        }
#define TOTAL(t) sums[t] += a[t], sums[B + t] += b[t];
        EACH(TOTAL)
    }
}

// Fades 8 columns of the state once for the whole block and adds its 8 corrections. Two rows at a time and two
// sums per row, so that additions don't wait for each other.
static __attribute__((noinline)) void update(h8 *s, const h8 *w, const h8 *e, h8 keep) {
    const h8 e0 = e[0], e1 = e[1], e2 = e[2], e3 = e[3], e4 = e[4], e5 = e[5], e6 = e[6], e7 = e[7];
    for (int r = 0; r < D; r += 2, w += 4 * B, s += D / 4) {
        const h8 *z = w + 2 * B;
        h8 x0 = w[0] * e0, x1 = z[0] * e0, y0 = w[4] * e4, y1 = z[4] * e4;
        x0 += w[1] * e1, x1 += z[1] * e1, y0 += w[5] * e5, y1 += z[5] * e5;
        x0 += w[2] * e2, x1 += z[2] * e2, y0 += w[6] * e6, y1 += z[6] * e6;
        x0 += w[3] * e3, x1 += z[3] * e3, y0 += w[7] * e7, y1 += z[7] * e7;
        x0 += y0, x1 += y1;
        s[0] = s[0] * keep + x0, s[D / 8] = s[D / 8] * keep + x1;
    }
}

void controlled_act(unsigned layerParams) {
    act_abi_invocation invocation;
    ACT_ABI_LOAD_INVOCATION32_OR_RETURN(layerParams, invocation);
    if (invocation.element_count != 32768u) return;
    const float *before = ACT_ABI_INPUT_PTR32(const float, invocation, 0u);
    const float *second = ACT_ABI_INPUT_PTR32(const float, invocation, 1u);
    float *after = ACT_ABI_OUTPUT_PTR32(float, invocation, 2u);
    const __fp16 *q = (const __fp16 *)(before + D * D), *k = q + D * D;
    const float *decay = second + 16, *beta = decay + D;
    const __fp16 *v = (const __fp16 *)(beta + D);
    __fp16 *out = (__fp16 *)(after + D * D);
    h8 *wide = (h8 *)(out + D * D);  // in the free 32 KB
    if (!(second[0] >= 1.0f && second[0] <= 128.0f)) return;  // also stops at a NaN
    const int tokens = (int)second[0];

    // The state is FP16 until the end, in the first half of its place. The second half is free until then.
    __fp16 *state = (__fp16 *)after;
    h8 *sums = (h8 *)(state + D * D), *keys = sums + 2 * B;
    const float up = find_scale(before, v, tokens), down = 1.0f / up;
    for (int i = 0; i < D * D; i++) state[i] = (__fp16)(before[i] * up);
    const __fp16 up16 = (__fp16)up, down16 = (__fp16)down, root16 = (__fp16)0.08838834764831845f;  // 1 / sqrt(128)
    const h8 grow = SPLAT(up16), shrink = SPLAT(down16), root = SPLAT(root16);

    for (int t0 = 0; t0 < tokens; t0 += B) {
        const int n = tokens - t0 < B ? tokens - t0 : B;
        gather(wide, (__fp16 *)keys, k + t0 * D, q + t0 * D, n);
        recall(sums, wide, keys, 1);  // sums[t][j]: token t's key times token j's key, then the same for queries

        // How much of token j's correction reaches token t: what is left of it by then, times how alike
        // token j's key is to token t's query (mix[t][j]) or key (mix[j][t]). j is before t, or the same for
        // queries, so both fit in one table. The stack is small.
        h8 mix[B][B], kept[B], left[B], rate[B];
        float fade[B], all = 1;  // fade[j]: what is left of token j's correction
        for (int t = 0; t < B; t++) {
            const int used = t < n;
            const float d = used ? decay[t0 + t] : 1.0f;
            all *= d;
            const __fp16 all16 = (__fp16)all, rate16 = (__fp16)(used ? beta[t0 + t] : 0.0f);
            kept[t] = SPLAT(all16), rate[t] = SPLAT(rate16);
            for (int j = 0; j < t; j++) fade[j] *= d;
            fade[t] = 1;
            const __fp16 *kk = (const __fp16 *)(sums + t), *qk = (const __fp16 *)(sums + B + t);
            for (int j = 0; j <= t; j++) {
                const __fp16 a = (__fp16)((float)kk[j] * fade[j]), b = (__fp16)((float)qk[j] * fade[j]);
                mix[j][t] = SPLAT(a), mix[t][j] = SPLAT(b);  // for j == t only the second is used
            }
        }
        for (int j = 0; j < B; j++) {
            const __fp16 x = (__fp16)fade[j];
            left[j] = SPLAT(x);
        }

        for (int c = 0; c < D; c += 8) {  // 8 columns of the state from top to bottom
            // Recall (a) and look up (b) in the block's first state, for all 8 tokens at once.
            recall(sums, wide, (const h8 *)(state + c), D / 8);
            // Token by token: add what the block's earlier tokens changed, and get the correction e.
            h8 a[B], b[B], e[B];
            const h8 *vt = (const h8 *)(v + t0 * D + c);
            h8 *to = (h8 *)(out + t0 * D + c);
#define BEGIN(t) a[t] = sums[t] * kept[t], b[t] = sums[B + t] * kept[t];
            EACH(BEGIN)
            // The loops over tokens are written out: fixed indices let a, b and e live in registers.
#define LOAD(t) if (t < n) e[t] = vt[(t) * D / 8] * grow; else e[t] = SPLAT(0);
            EACH(LOAD)
#define SOLVE(t) e[t] = rate[t] * (e[t] - a[t]);
#define PASS(j, t) a[t] += mix[j][t] * e[j];
#define LOOK(j, t) b[t] += mix[t][j] * e[j];
            SOLVE(0) PASS(0, 1) PASS(0, 2) PASS(0, 3) PASS(0, 4) PASS(0, 5) PASS(0, 6) PASS(0, 7)
            SOLVE(1) PASS(1, 2) PASS(1, 3) PASS(1, 4) PASS(1, 5) PASS(1, 6) PASS(1, 7)
            SOLVE(2) PASS(2, 3) PASS(2, 4) PASS(2, 5) PASS(2, 6) PASS(2, 7)
            SOLVE(3) PASS(3, 4) PASS(3, 5) PASS(3, 6) PASS(3, 7)
            SOLVE(4) PASS(4, 5) PASS(4, 6) PASS(4, 7)
            SOLVE(5) PASS(5, 6) PASS(5, 7)
            SOLVE(6) PASS(6, 7)
            SOLVE(7)
            LOOK(0, 0) LOOK(0, 1) LOOK(0, 2) LOOK(0, 3) LOOK(0, 4) LOOK(0, 5) LOOK(0, 6) LOOK(0, 7)
            LOOK(1, 1) LOOK(1, 2) LOOK(1, 3) LOOK(1, 4) LOOK(1, 5) LOOK(1, 6) LOOK(1, 7)
            LOOK(2, 2) LOOK(2, 3) LOOK(2, 4) LOOK(2, 5) LOOK(2, 6) LOOK(2, 7)
            LOOK(3, 3) LOOK(3, 4) LOOK(3, 5) LOOK(3, 6) LOOK(3, 7)
            LOOK(4, 4) LOOK(4, 5) LOOK(4, 6) LOOK(4, 7)
            LOOK(5, 5) LOOK(5, 6) LOOK(5, 7)
            LOOK(6, 6) LOOK(6, 7)
            LOOK(7, 7)
#define WRITE(t) if (t < n) to[(t) * D / 8] = b[t] * root * shrink;
            EACH(WRITE)
#define FADE(t) e[t] *= left[t];
            EACH(FADE)
            update((h8 *)(state + c), wide, e, kept[B - 1]);
        }
    }

    // Back to FP32, in place from the end, because a number's new place is never before its old one.
    for (int i = D * D - 1; i >= 0; i--) {
        const float x = (float)state[i] * down;
        after[i] = x;
    }
}
