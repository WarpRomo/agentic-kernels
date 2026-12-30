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
typedef __fp16 h4 __attribute__((vector_size(8)));
#define SPLAT(x) ((f4){(x), (x), (x), (x)})
#define WIDEN(x) __builtin_convertvector((x), f4)

// Every number of a row of k or q, repeated 4 times, so that the loops below only need plain loads.
static __attribute__((noinline)) void spread(f4 *to, const __fp16 *row) {
    for (int r = 0; r < D; r += 4, to += 4 * 2 * B) {
        const float a = row[r], b = row[r + 1], c = row[r + 2], d = row[r + 3];
        to[0] = SPLAT(a), to[2 * B] = SPLAT(b), to[4 * B] = SPLAT(c), to[6 * B] = SPLAT(d);
    }
}

// The products of one key with another key and with a query.
static __attribute__((noinline)) void products(const h4 *kj, const h4 *kt, const h4 *qt, float *kk, float *qk) {
    f4 a = SPLAT(0), b = a, c = a, d = a;
    for (int r = 0; r < D / 4; r += 2) {
        const f4 x = WIDEN(kj[r]), y = WIDEN(kj[r + 1]);
        a += x * WIDEN(kt[r]), b += y * WIDEN(kt[r + 1]);
        c += x * WIDEN(qt[r]), d += y * WIDEN(qt[r + 1]);
    }
    a += b, c += d;
    *kk = a[0] + a[1] + a[2] + a[3];
    *qk = c[0] + c[1] + c[2] + c[3];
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
    const float scale = 0.08838834764831845f;  // 1 / sqrt(128)

    const float *from = before;  // the first block reads the old state, the others the new one
    for (int t0 = 0; t0 < tokens; t0 += B, from = state) {
        const int n = tokens - t0 < B ? tokens - t0 : B;
        if (n < B)  // the missing tokens of a short last block get zeros, which change nothing
            for (int i = 0; i < D * 2 * B; i++) wide[i] = SPLAT(0);

        // How much of token j's correction reaches token t: what is left of it by then, times how alike
        // token j's key is to token t's query (mix[t][j]) or key (mix[j][t]). j is before t, or the same for
        // queries, so both fit in one table. The stack is small.
        f4 mix[B][B], kept[B], kept_out[B], left[B], rate[B];
        float fade[B], all = 1;  // fade[j]: what is left of token j's correction
        for (int t = 0; t < B; t++) {
            const int used = t < n;
            const float d = used ? decay[t0 + t] : 1.0f;
            all *= d;
            kept[t] = SPLAT(all), kept_out[t] = SPLAT(all * scale);
            rate[t] = SPLAT(used ? beta[t0 + t] : 0.0f);
            for (int j = 0; j < t; j++) fade[j] *= d;
            fade[t] = 1;
            const __fp16 *kt = k + (t0 + t) * D, *qt = q + (t0 + t) * D;
            if (used) spread(wide + t, kt), spread(wide + B + t, qt);
            for (int j = 0; j <= t; j++) {
                float a = 0, b = 0;
                if (used) products((const h4 *)(k + (t0 + j) * D), (const h4 *)kt, (const h4 *)qt, &a, &b);
                a *= fade[j], b *= fade[j] * scale;
                mix[j][t] = SPLAT(a), mix[t][j] = SPLAT(b);  // for j == t only the second is used
            }
        }
        for (int j = 0; j < B; j++) left[j] = SPLAT(fade[j]);

        for (int c = 0; c < D; c += 4) {  // 4 columns of the state from top to bottom, all in registers
            // Recall (a) and look up (b) in the block's first state, for all 8 tokens at once.
            f4 a[B], b[B], e[B];  // only constant indices, so these live in registers
#define ZERO(t) a[t] = SPLAT(0), b[t] = SPLAT(0);
            EACH(ZERO)
            const f4 *w = wide, *s = (const f4 *)(from + c);
            for (int r = 0; r < D; r++, w += 2 * B, s += D / 4) {
                const f4 x = *s;
#define READ(t) a[t] += w[t] * x, b[t] += w[B + t] * x;
                EACH(READ)
            }
            // Token by token: add what the block's earlier tokens changed, and get the correction e.
            const h4 *vt = (const h4 *)(v + t0 * D + c);
            h4 *to = (h4 *)(out + t0 * D + c);
#define BEGIN(t) a[t] *= kept[t], b[t] *= kept_out[t];
            EACH(BEGIN)
#define SOLVE(t) e[t] = t < n ? rate[t] * (WIDEN(vt[t < n ? t * (D / 4) : 0]) - a[t]) : SPLAT(0);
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
#define WRITE(t) if (t < n) to[t * (D / 4)] = __builtin_convertvector(b[t], h4);
            EACH(WRITE)

            // Fade the state once for the whole block and add its 8 corrections. Two rows at a time and
            // two sums per row, so that additions don't wait for each other.
#define FADE(t) e[t] *= left[t];
            EACH(FADE)
            const f4 keep = kept[B - 1];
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
}
