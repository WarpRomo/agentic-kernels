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

// The block's keys and queries as FP32: [128 channels][8 tokens of k, then 8 of q]. FP16 is converted one number
// at a time. The missing tokens of a short last block get zeros, which change nothing.
static __attribute__((noinline)) void gather(float *to, const __fp16 *k, const __fp16 *q, int n) {
    for (int t = 0; t < B; t++, k += D, q += D)
        for (int r = 0; r < D; r++) {
            to[r * 2 * B + t] = t < n ? (float)k[r] : 0.0f;
            to[r * 2 * B + B + t] = t < n ? (float)q[r] : 0.0f;
        }
}

// The products of tokens t and t + 1's keys (kk) and queries (qk) with the block's 8 keys.
static __attribute__((noinline)) void products(const float *row, int t, f4 kk[2][2], f4 qk[2][2]) {
    const f4 zero = SPLAT(0);
    f4 a = zero, b = zero, c = zero, d = zero, e = zero, f = zero, g = zero, h = zero;
    for (int r = 0; r < D; r++, row += 2 * B) {
        const f4 x = *(const f4 *)row, y = *(const f4 *)(row + 4);
        const f4 k0 = SPLAT(row[t]), k1 = SPLAT(row[t + 1]), q0 = SPLAT(row[B + t]), q1 = SPLAT(row[B + t + 1]);
        a += k0 * x, b += k0 * y, c += k1 * x, d += k1 * y;
        e += q0 * x, f += q0 * y, g += q1 * x, h += q1 * y;
    }
    kk[0][0] = a, kk[0][1] = b, kk[1][0] = c, kk[1][1] = d;
    qk[0][0] = e, qk[0][1] = f, qk[1][0] = g, qk[1][1] = h;
}

// Repeats every number 4 times, so that the loops over the state only need plain loads. It works in place, from
// the end, because a number's new place is never before its old one.
static __attribute__((noinline)) void spread(f4 *wide) {
    const float *narrow = (const float *)wide;
    for (int i = D * 2 * B - 1; i >= 0; i--) {
        const float x = narrow[i];
        wide[i] = SPLAT(x);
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
    const float scale = 0.08838834764831845f;  // 1 / sqrt(128)

    const float *from = before;  // the first block reads the old state, the others the new one
    for (int t0 = 0; t0 < tokens; t0 += B, from = state) {
        const int n = tokens - t0 < B ? tokens - t0 : B;
        gather((float *)wide, k + t0 * D, q + t0 * D, n);

        // How much of token j's correction reaches token t: what is left of it by then, times how alike
        // token j's key is to token t's query (mix[t][j]) or key (mix[j][t]). j is before t, or the same for
        // queries, so both fit in one table. The stack is small.
        f4 mix[B][B];
        f4 kk[2][2], qk[2][2];
        float kept[B], rate[B], fade[B], all = 1;  // fade[j]: what is left of token j's correction
        for (int t = 0; t < B; t++) {
            const int used = t < n;
            const float d = used ? decay[t0 + t] : 1.0f;
            all *= d;
            kept[t] = all;
            rate[t] = used ? beta[t0 + t] : 0.0f;
            for (int j = 0; j < t; j++) fade[j] *= d;
            fade[t] = 1;
            if (t % 2 == 0) products((const float *)wide, t, kk, qk);
            for (int j = 0; j <= t; j++) {
                const float a = kk[t % 2][j / 4][j % 4] * fade[j], b = qk[t % 2][j / 4][j % 4] * fade[j];
                mix[j][t] = SPLAT(a), mix[t][j] = SPLAT(b);  // for j == t only the second is used
            }
        }
        spread(wide);

        for (int c = 0; c < D; c += 4) {  // 4 columns of the state from top to bottom, all in registers
            // Recall (a) and look up (b) in the block's first state, for all 8 tokens at once.
            f4 a[B], b[B], e[B];
#define ZERO(t) a[t] = SPLAT(0), b[t] = SPLAT(0);
            EACH(ZERO)
            const f4 *w = wide, *s = (const f4 *)(from + c);
            // Four rows per round, so that the 16 sums always have an addition ready to start.
            for (int r = 0; r < D; r += 4, w += 4 * 2 * B, s += D) {
                const f4 x0 = s[0], x1 = s[D / 4], x2 = s[D / 2], x3 = s[3 * D / 4];
#define READ0(t) a[t] += w[t] * x0, b[t] += w[B + t] * x0;
#define READ1(t) a[t] += w[2 * B + t] * x1, b[t] += w[3 * B + t] * x1;
#define READ2(t) a[t] += w[4 * B + t] * x2, b[t] += w[5 * B + t] * x2;
#define READ3(t) a[t] += w[6 * B + t] * x3, b[t] += w[7 * B + t] * x3;
                EACH(READ0) EACH(READ1) EACH(READ2) EACH(READ3)
            }
            // Token by token: add what the block's earlier tokens changed, and get the correction e.
            const __fp16 *vt = v + t0 * D + c;
            __fp16 *to = out + t0 * D + c;
#define BEGIN(t) a[t] *= SPLAT(kept[t]), b[t] *= SPLAT(kept[t]);
            EACH(BEGIN)
            // The loops over tokens are written out: fixed indices let a, b and e live in registers.
#define V(t, i) (float)vt[(t) * D + (i)]
#define LOAD(t) if (t < n) e[t] = (f4){V(t, 0), V(t, 1), V(t, 2), V(t, 3)}; else e[t] = SPLAT(0);
            EACH(LOAD)
#define SOLVE(t) e[t] = SPLAT(rate[t]) * (e[t] - a[t]);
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
#define PUT(t, i) to[(t) * D + (i)] = (__fp16)b[t][i];
#define WRITE(t) if (t < n) { b[t] *= SPLAT(scale); PUT(t, 0) PUT(t, 1) PUT(t, 2) PUT(t, 3) }
            EACH(WRITE)

            // Fade the state once for the whole block and add its 8 corrections. Four rows at a time and
            // two sums per row, so that additions don't wait for each other.
#define FADE(t) e[t] *= SPLAT(fade[t]);
            EACH(FADE)
            const f4 keep = SPLAT(kept[B - 1]);
            const f4 *old = (const f4 *)(from + c);
            f4 *new = (f4 *)(state + c);
            w = wide;
            for (int r = 0; r < D; r += 4, w += 4 * 2 * B, old += D, new += D) {
#define ROWS(X) X(0) X(1) X(2) X(3)
#define AT(i, t) w[(i) * 2 * B + (t)] * e[t]
#define START(i) x[i] = old[(i) * D / 4] * keep, y[i] = AT(i, 4);
#define ADD0(i) x[i] += AT(i, 0), y[i] += AT(i, 5);
#define ADD1(i) x[i] += AT(i, 1), y[i] += AT(i, 6);
#define ADD2(i) x[i] += AT(i, 2), y[i] += AT(i, 7);
#define ADD3(i) x[i] += AT(i, 3);
#define STORE(i) new[(i) * D / 4] = x[i] + y[i];
                f4 x[4], y[4];
                ROWS(START) ROWS(ADD0) ROWS(ADD1) ROWS(ADD2) ROWS(ADD3) ROWS(STORE)
            }
        }
    }
}
