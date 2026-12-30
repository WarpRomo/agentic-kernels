#include <npunlock/npu3720_kernel.h>
// Gated DeltaNet on Intel's NPU, 8 tokens at a time, in vectors of 4 FP32 numbers.
//
// One core takes one head and up to 128 tokens, and every launch runs 4 cores.
//   first:   state [128][128] FP32, then q and k [128][128] FP16
//   second:  tokens in use, 15 zeros, decay [128], beta [128], all FP32, then v [128][128] FP16
//   out:     the new state [128][128] FP32, then the output [128][128] FP16. 32 KB after that are free.
//
// Within a block of 8 tokens, the state before token t is the block's first state, faded, plus the
// corrections of the block's earlier tokens. So the big state is read once and written once per block, and
// what the tokens of a block do to each other goes through the 8x8 products of their keys and queries.
#define D 128
#define B 8  // tokens per block
#define EACH(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7)
typedef float f4 __attribute__((vector_size(16)));
#define SPLAT(x) ((f4){(x), (x), (x), (x)})

typedef int i4 __attribute__((vector_size(16)));
typedef unsigned u4 __attribute__((vector_size(16)));
typedef short s8 __attribute__((vector_size(16)));
#define INTS(x) ((i4){(x), (x), (x), (x)})

// FP16 is converted 4 numbers at a time, with integer vectors: this compiler has no working FP16 vectors.
// halves: each number's 16 bits at the top of an int. The exponent moves to FP32's place, and the multiplication
// corrects its offset. Infinity and NaN get FP32's largest exponent.
static inline __attribute__((always_inline)) f4 widen(i4 halves) {
    const i4 special = ((halves & INTS(0x7c000000)) == INTS(0x7c000000)) & INTS(0x7f800000);
    const i4 bits = (halves >> 3) & INTS((int)0x8fffffffu);
    return (f4)((i4)((f4)bits * SPLAT(0x1p112f)) | special);
}
// The first or last 4 of 8 FP16 numbers.
#define FIRST4(x) widen((i4)__builtin_shufflevector((s8){0}, (x), 0, 8, 0, 9, 0, 10, 0, 11))
#define LAST4(x) widen((i4)__builtin_shufflevector((s8){0}, (x), 0, 12, 0, 13, 0, 14, 0, 15))

// The opposite, rounded to the nearest: each number's 16 bits at the bottom of an int. Below FP16's normal
// numbers (0.00006) it gives zero, too large numbers give infinity.
static inline __attribute__((always_inline)) i4 narrow(f4 x) {
    const i4 bits = (i4)x, size = bits & INTS(0x7fffffff);
    i4 half = (size - INTS((112 << 23) - 0x1000)) >> 13;
    half &= half >= INTS(0x400);
    const i4 large = half > INTS(0x7c00), nan = (size > INTS(0x7f800000)) & INTS(0x200);
    half = (half & ~large) | (INTS(0x7c00) & large) | nan;
    return half | ((bits >> 16) & INTS(0x8000));
}

// One token's keys or queries as FP32, each number repeated 4 times, so that the loops over the state only need
// plain loads. The numbers of a channel are 16 vectors apart.
static __attribute__((noinline)) void spread(f4 *to, const __fp16 *from) {
    const s8 *x = (const s8 *)from;
    for (int r = 0; r < D; r += 8, x++, to += 8 * 2 * B) {
        const f4 a = FIRST4(*x), b = LAST4(*x);
#define COPY(i) to[(i) * 2 * B] = __builtin_shufflevector(a, a, i, i, i, i); \
                to[((i) + 4) * 2 * B] = __builtin_shufflevector(b, b, i, i, i, i);
        COPY(0) COPY(1) COPY(2) COPY(3)
    }
}

// The products of the block's keys (kk[t]) and queries (qk[t]) with its keys j = 0..3, then 4..7. Only those with
// j up to t are needed, so the second half skips t = 0..3.
#define FOUR(w) __builtin_shufflevector(__builtin_shufflevector((w)[0], (w)[1], 0, 4, 0, 4), \
                                        __builtin_shufflevector((w)[2], (w)[3], 0, 4, 0, 4), 0, 1, 4, 5)
static __attribute__((noinline)) void products(const f4 *wide, f4 kk[B][2], f4 qk[B][2]) {
    f4 a[B], b[B];
#define ZERO(t) a[t] = SPLAT(0), b[t] = SPLAT(0);
#define READ(t) a[t] += w[t] * x, b[t] += w[B + t] * x;
    EACH(ZERO)
    const f4 *w = wide;
    for (int r = 0; r < D; r++, w += 2 * B) {
        const f4 x = FOUR(w);
        EACH(READ)
    }
#define KEEP(t) kk[t][0] = a[t], qk[t][0] = b[t], kk[t][1] = SPLAT(0), qk[t][1] = SPLAT(0);
    EACH(KEEP)
    EACH(ZERO)
    w = wide;
    for (int r = 0; r < D; r++, w += 2 * B) {
        const f4 x = FOUR(w + 4);
        READ(4) READ(5) READ(6) READ(7)
    }
#define KEEP2(t) kk[t][1] = a[t], qk[t][1] = b[t];
    KEEP2(4) KEEP2(5) KEEP2(6) KEEP2(7)
}

// How much of token j's correction reaches token t: what is left of it by then, times how alike
// token j's key is to token t's query (mix[t][j]) or key (mix[j][t]). j is before t, or the same for
// queries, so both fit in one table. The stack is small.
typedef struct { f4 mix[B][B], kept[B], left[B], rate[B]; } table;
static __attribute__((noinline)) void relate(table *m, const f4 *wide, const float *decay, const float *beta, int n) {
    f4 kk[B][2], qk[B][2];
    products(wide, kk, qk);
    float fade[B], all = 1;  // fade[j]: what is left of token j's correction
    for (int t = 0; t < B; t++) {
        const int used = t < n;
        const float d = used ? decay[t] : 1.0f;
        all *= d;
        m->kept[t] = SPLAT(all);
        m->rate[t] = SPLAT(used ? beta[t] : 0.0f);
        for (int j = 0; j < t; j++) fade[j] *= d;
        fade[t] = 1;
        for (int j = 0; j <= t; j++) {
            const float a = kk[t][j / 4][j % 4] * fade[j], b = qk[t][j / 4][j % 4] * fade[j];
            m->mix[j][t] = SPLAT(a), m->mix[t][j] = SPLAT(b);  // for j == t only the second is used
        }
    }
    for (int j = 0; j < B; j++) m->left[j] = SPLAT(fade[j]);
}

// Everything that touches the state, for one block of n tokens. It and relate are functions of their own so that
// their stacks don't add up.
static __attribute__((noinline)) void run(const table *m, const f4 *wide, const float *from, float *state,
                                          const __fp16 *v, __fp16 *out, int n) {
    for (int c = 0; c < D; c += 4) {  // 4 columns of the state from top to bottom, all in registers
        // Recall (a) and look up (b) in the block's first state, for all 8 tokens at once.
        f4 a[B], b[B], e[B];
        EACH(ZERO)
        // The keys first, then the queries: with 8 sums at a time, 4 rows per round fit in the registers.
        const f4 *w = wide, *s = (const f4 *)(from + c);
#define ROWS4(sum, at, t) sum[t] += w[(at) + t] * x0, sum[t] += w[2 * B + (at) + t] * x1, \
                          sum[t] += w[4 * B + (at) + t] * x2, sum[t] += w[6 * B + (at) + t] * x3;
#define RECALL(t) ROWS4(a, 0, t)
#define LOOKUP(t) ROWS4(b, B, t)
        for (int r = 0; r < D; r += 4, w += 8 * B, s += D) {
            const f4 x0 = s[0], x1 = s[D / 4], x2 = s[D / 2], x3 = s[3 * D / 4];
            EACH(RECALL)
        }
        w = wide, s = (const f4 *)(from + c);
        for (int r = 0; r < D; r += 4, w += 8 * B, s += D) {
            const f4 x0 = s[0], x1 = s[D / 4], x2 = s[D / 2], x3 = s[3 * D / 4];
            EACH(LOOKUP)
        }
        // Token by token: add what the block's earlier tokens changed, and get the correction e.
        const s8 *vt = (const s8 *)(v + c / 8 * 8);
        unsigned *to = (unsigned *)(out + c);
#define BEGIN(t) a[t] *= m->kept[t], b[t] *= m->kept[t];
        EACH(BEGIN)
        // The loops over tokens are written out: fixed indices let a, b and e live in registers.
#define LOAD(t) e[t] = t >= n ? SPLAT(0) : c % 8 ? LAST4(vt[(t) * D / 8]) : FIRST4(vt[(t) * D / 8]);
        EACH(LOAD)
#define SOLVE(t) e[t] = m->rate[t] * (e[t] - a[t]);
#define PASS(j, t) a[t] += m->mix[j][t] * e[j];
#define LOOK(j, t) b[t] += m->mix[t][j] * e[j];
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
        // Two FP16 numbers per int.
#define WRITE(t) if (t < n) { \
            const u4 x = (u4)narrow(b[t] * SPLAT(0.08838834764831845f)); \
            to[(t) * D / 2] = x[0] | (x[1] << 16), to[(t) * D / 2 + 1] = x[2] | (x[3] << 16); \
        }
        EACH(WRITE)  // the factor is 1 / sqrt(128)

        // Fade the state once for the whole block and add its 8 corrections. Two rows at a time and
        // two sums per row, so that additions don't wait for each other.
#define FADE(t) e[t] *= m->left[t];
        EACH(FADE)
        const f4 keep = m->kept[B - 1];
        const f4 *old = (const f4 *)(from + c);
        f4 *new = (f4 *)(state + c);
        w = wide;
        for (int r = 0; r < D; r += 2, w += 4 * B, old += D / 2, new += D / 2) {
            const f4 *z = w + 2 * B;
            f4 x0 = old[0] * keep, x1 = old[D / 4] * keep, y0 = w[4] * e[4], y1 = z[4] * e[4];
            x0 += w[0] * e[0], x1 += z[0] * e[0], y0 += w[5] * e[5], y1 += z[5] * e[5];
            x0 += w[1] * e[1], x1 += z[1] * e[1], y0 += w[6] * e[6], y1 += z[6] * e[6];
            x0 += w[2] * e[2], x1 += z[2] * e[2], y0 += w[7] * e[7], y1 += z[7] * e[7];
            x0 += w[3] * e[3], x1 += z[3] * e[3];
            new[0] = x0 + y0, new[D / 4] = x1 + y1;
        }
    }
}

void controlled_act(unsigned layerParams) {
    act_abi_invocation invocation;
    ACT_ABI_LOAD_INVOCATION32_OR_RETURN(layerParams, invocation);
    if (invocation.element_count != 32768u) return;
    const float *before = ACT_ABI_INPUT_PTR32(const float, invocation, 0u);
    const float *second = ACT_ABI_INPUT_PTR32(const float, invocation, 1u);
    float *state = ACT_ABI_OUTPUT_PTR32(float, invocation, 2u);
    const __fp16 *q = (const __fp16 *)(before + D * D), *k = q + D * D;
    const float *decay = second + 16, *beta = decay + D;
    const __fp16 *v = (const __fp16 *)(beta + D);
    __fp16 *out = (__fp16 *)(state + D * D);
    f4 *wide = (f4 *)(out + D * D);  // [128 channels][8 of k, then 8 of q], in the free 32 KB
    if (!(second[0] >= 1.0f && second[0] <= 128.0f)) return;  // also stops at a NaN
    const int tokens = (int)second[0];

    const float *from = before;  // the first block reads the old state, the others the new one
    for (int t0 = 0; t0 < tokens; t0 += B, from = state) {
        const int n = tokens - t0 < B ? tokens - t0 : B;
        for (int t = 0; t < n; t++) spread(wide + t, k + (t0 + t) * D), spread(wide + B + t, q + (t0 + t) * D);
        for (int t = n; t < B; t++)  // the missing tokens of a short last block get zeros, which change nothing
            for (int r = 0; r < D; r++) wide[r * 2 * B + t] = SPLAT(0), wide[r * 2 * B + B + t] = SPLAT(0);
        table m;
        relate(&m, wide, decay + t0, beta + t0, n);
        run(&m, wide, from, state, v + t0 * D, out + t0 * D, n);
    }
}
