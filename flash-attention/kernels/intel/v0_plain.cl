// Flash Attention for Intel GPUs, the obvious way: one row of Q at a time, straight from the formula.
//
// `pack` runs once before `attention` and hands it K in a buffer of [heads, padded, D], where
// `padded` is the length rounded up to 16. Here it only copies. The order inside is up to the kernel.
//
// `attention` runs in groups of 16 lanes, which form one sub-group. Each group owns M rows of Q of one
// head. The next line sets M for heads of 64 and 128 channels.
// ROWS 64:1 128:1
//
// Inputs and outputs are FP16. All sums are 32-bit.
//
// Build options: -DD=64 or 128, -DM=<rows of Q per group>, -DCAUSAL=0 or 1
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

__kernel void pack(__global const half* k, __global half* packed, int length) {
    const int c = get_global_id(0), row = get_global_id(1), head = get_global_id(2);
    const int padded = get_global_size(1);
    packed[((long)head * padded + row) * D + c] =
        row < length ? k[((long)head * length + row) * D + c] : 0;
}

// q times one row of K. Every lane adds up its share of the channels.
float score(__global const half* q, __global const half* k, int lane) {
    float sum = 0;
    for (int c = lane; c < D; c += 16) sum += convert_float(q[c]) * convert_float(k[c]);
    return sub_group_reduce_add(sum);
}

// `scale` is log2(e) / sqrt(D), so 2^(score * scale) is e^(score / sqrt(D)).
__attribute__((intel_reqd_sub_group_size(16))) __kernel void attention(
    __global const half* q_all, __global const half* packed_all, __global const half* v_all,
    __global half* out_all, int q_length, int kv_length, float scale) {
    const int lane = get_sub_group_local_id(), row = get_group_id(0);
    const long head = get_group_id(1);
    const int padded = (kv_length + 15) & ~15;
    __global const half* q = q_all + (head * q_length + row) * D;
    __global const half* k = packed_all + head * padded * D;
    __global const half* v = v_all + head * kv_length * D;
    __global half* out = out_all + (head * q_length + row) * D;
    const int end = CAUSAL ? min(row + 1, kv_length) : kv_length;

    float top = -INFINITY;  // the largest score, so that no weight gets too large
    for (int t = 0; t < end; t++) top = fmax(top, score(q, k + t * D, lane) * scale);

    float total = 0, sum[D / 16];
    for (int i = 0; i < D / 16; i++) sum[i] = 0;
    for (int t = 0; t < end; t++) {
        const float weight = exp2(score(q, k + t * D, lane) * scale - top);
        total += weight;
        for (int i = 0; i < D / 16; i++) sum[i] += weight * convert_float(v[t * D + i * 16 + lane]);
    }
    for (int i = 0; i < D / 16; i++) out[i * 16 + lane] = convert_half(sum[i] / total);
}
