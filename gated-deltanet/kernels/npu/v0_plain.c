#include <npunlock/npu3720_kernel.h>
// Gated DeltaNet on Intel's NPU, the obvious way: token by token, straight from the formula.
//
// One core takes one head and up to 128 tokens, and every launch runs 4 cores.
//   first:   state [128][128] FP32, then q and k [128][128] FP16
//   second:  tokens in use, 15 zeros, decay [128], beta [128], all FP32, then v [128][128] FP16
//   out:     the new state [128][128] FP32, then the output [128][128] FP16. 32 KB after that are free.
#define D 128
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
    if (!(second[0] >= 1.0f && second[0] <= 128.0f)) return;  // also stops at a NaN
    const int tokens = (int)second[0];

    for (int i = 0; i < D * D; i++) state[i] = before[i];
    for (int t = 0; t < tokens; t++) {
        float sum[D];
        for (int c = 0; c < D; c++) sum[c] = 0;
        for (int r = 0; r < D; r++)  // forget a little, then recall
            for (int c = 0; c < D; c++) {
                state[r * D + c] *= decay[t];
                sum[c] += (float)k[t * D + r] * state[r * D + c];
            }
        for (int c = 0; c < D; c++) sum[c] = beta[t] * ((float)v[t * D + c] - sum[c]);
        for (int r = 0; r < D; r++)  // correct it
            for (int c = 0; c < D; c++) state[r * D + c] += (float)k[t * D + r] * sum[c];
        for (int c = 0; c < D; c++) sum[c] = 0;
        for (int r = 0; r < D; r++)  // look it up
            for (int c = 0; c < D; c++) sum[c] += (float)q[t * D + r] * state[r * D + c];
        for (int c = 0; c < D; c++) out[t * D + c] = (__fp16)(sum[c] * 0.08838834764831845f);
    }
}
