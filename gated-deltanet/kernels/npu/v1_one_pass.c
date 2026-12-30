#include <npunlock/npu3720_kernel.h>
// One pass over the state per token instead of three, 4 numbers at a time. A pass writes the last
// token's correction, reads its output, fades, and recalls for the next token.
// The layout of the inputs and the output is explained in v0_plain.c.
#define D 128
#define N (D / 4)
typedef float f4 __attribute__((vector_size(16)));
void controlled_act(unsigned layerParams) {
    act_abi_invocation invocation;
    ACT_ABI_LOAD_INVOCATION32_OR_RETURN(layerParams, invocation);
    if (invocation.element_count != 32768u) return;
    const f4 *before = ACT_ABI_INPUT_PTR32(const f4, invocation, 0u);
    const float *second = ACT_ABI_INPUT_PTR32(const float, invocation, 1u);
    f4 *state = ACT_ABI_OUTPUT_PTR32(f4, invocation, 2u);
    const __fp16 *q = (const __fp16 *)(before + D * N), *k = q + D * D;
    const float *decay = second + 16, *beta = decay + D;
    const __fp16 *v = (const __fp16 *)(beta + D);
    __fp16 *out = (__fp16 *)(state + D * N);
    if (!(second[0] >= 1.0f && second[0] <= 128.0f)) return;
    const int tokens = (int)second[0];

    f4 fix[N], recalled[N], seen[N];
    const f4 zero = {0};
    for (int c = 0; c < N; c++) fix[c] = zero;
    for (int t = 0; t <= tokens; t++) {
        const f4 *from = t ? state : before;
        const float fade = t < tokens ? decay[t] : 1.0f;
        for (int c = 0; c < N; c++) recalled[c] = seen[c] = zero;
        for (int r = 0; r < D; r++) {
            const float k0 = t ? (float)k[(t - 1) * D + r] : 0.0f, q0 = t ? (float)q[(t - 1) * D + r] : 0.0f;
            const float k1 = t < tokens ? (float)k[t * D + r] : 0.0f;
            for (int c = 0; c < N; c++) {
                f4 x = from[r * N + c] + k0 * fix[c];
                seen[c] += q0 * x;
                x *= fade;
                recalled[c] += k1 * x;
                state[r * N + c] = x;
            }
        }
        if (t)
            for (int c = 0; c < D; c++) out[(t - 1) * D + c] = (__fp16)(((float *)seen)[c] * 0.08838834764831845f);
        if (t < tokens)
            for (int c = 0; c < D; c++) ((float *)fix)[c] = beta[t] * ((float)v[t * D + c] - ((float *)recalled)[c]);
    }
}
