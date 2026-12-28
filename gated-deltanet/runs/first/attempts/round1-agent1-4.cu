// Gated DeltaNet, forward pass. For one head, with a state S of 128 x 128 numbers:
//
//   for each token t:   S = decay_t * S                      forget a little
//                       x = beta_t * (v_t - k_t S)           what S gets wrong about this key
//                       S = S + k_t^T x                      correct it
//                       out_t = scale * q_t S                look something up
//
// One token at a time is hopeless on a GPU, so this works on chunks of 32 tokens. With S0 the
// state before the chunk and d(t, s) the decay between tokens s and t, writing the loop out gives
//
//   R   = V - d * K S0                     what S0 alone gets wrong
//   X   = Fix * R                          the corrections
//   out = scale * (d * Q S0 + G X)
//   S   = d * S0 + K^T (X aged to the end of the chunk)
//
// With L(t, s) = beta_t d(t, s) (k_t . k_s) for s < t:
//   Fix = (I + L)^-1 beta                  G(t, s) = d(t, s) (q_t . k_s) for s <= t
// Both are 32 x 32 and neither needs S.
//
// Step 1, `prepare`: Fix and log d for every chunk, all at the same time. It reads only K.
// Step 2, `stream`: carry S through the chunks in order, one block per head. The columns of S never
//                   meet, so each warp keeps 16 of them in registers, and K and Q load only once.
//                   G is made here, where K and Q are at hand, instead of being stored by step 1.
#include "tensor_core.h"

static constexpr int CHUNK = 32, D = 128, WARPS = 8, THREADS = WARPS * 32;
static constexpr int PREPARED = CHUNK * CHUNK * 2 + CHUNK * 4;  // bytes per chunk

struct Args {
    const char *q, *k, *v, *beta;  // BF16 [batch, tokens, heads, D], beta without D
    const float* gate;             // log(decay) [batch, tokens, heads]
    const float* state_in;         // [batch, heads, D, D] or null for zeros
    char* out;                     // like v
    float* state_out;              // like state_in
    char* prepared;                // per chunk: Fix (BF16, CHUNK x CHUNK), then log d (floats)
    int tokens, heads, chunks;
    float scale;
};

__device__ __forceinline__ float from_bf16(uint16_t x) { return __uint_as_float((uint32_t)x << 16); }

// Address of 16-byte piece `piece` of row `row`. The XOR spreads rows over memory banks.
__device__ __forceinline__ uint32_t at(uint32_t base, int row, int piece, int row_bytes) {
    return base + row * row_bytes + ((piece ^ (row & (row_bytes / 16 - 1) & 7)) << 4);
}

// Fetch rows [first, first + CHUNK) of a [tokens, heads, D] table. Rows past the end are zeros.
template <int COUNT>
__device__ __forceinline__ void fetch(uint32_t to, const char* table, const Args& a, int head,
                                      int first, int piece0, int pieces) {
    for (int i = threadIdx.x; i < CHUNK * pieces; i += COUNT) {
        const int row = i / pieces, piece = i % pieces;
        const bool real = first + row < a.tokens;
        const size_t from = ((size_t)(real ? first + row : 0) * a.heads + head) * D * 2;
        copy_async(at(to, row, piece, pieces * 16), table + from + (piece0 + piece) * 16,
                   real ? 16 : 0);
    }
}

// Running decay inside the chunk, d(t, start), and beta. Past the end: no decay, beta 0.
__device__ __forceinline__ void load_gates(float* decay, float* beta, const Args& a, size_t batch,
                                           int head, int first) {
    const int t = threadIdx.x;
    if (t < CHUNK) {
        const bool real = first + t < a.tokens;
        const size_t from = ((batch * a.tokens) + first + t) * a.heads + head;
        decay[t] = real ? a.gate[from] : 0.0f;
        beta[t] = real ? from_bf16(((const uint16_t*)a.beta)[from]) : 0.0f;
    }
    __syncthreads();
    // Sum of the logs up to each token: within a warp, then the first warp's total.
    float sum = t < CHUNK ? decay[t] : 0.0f;
    for (int step = 1; step < 32; step <<= 1) {
        const float other = __shfl_up_sync(~0u, sum, step);
        if ((t & 31) >= step) sum += other;
    }
    if (t == 31) decay[0] = sum;
    __syncthreads();
    if (t >= 32 && t < CHUNK) sum += decay[0];
    __syncthreads();
    if (t < CHUNK) decay[t] = sum;  // still a log
    __syncthreads();
}

// c += A B^T for one 16-row group: A's rows start at `row_a`, B is [8 * COLUMNS, 16 * STEPS].
template <int COLUMNS, int STEPS>
__device__ __forceinline__ void multiply(float (&c)[COLUMNS][4], uint32_t a_base, int row_a,
                                         int a_bytes, uint32_t b_base, int b_bytes) {
    const int lane = threadIdx.x & 31;
    for (int i = 0; i < STEPS; i++) {
        uint32_t a[4], b[4];
        ldmatrix(a, at(a_base, row_a + (lane & 7) + ((lane >> 3) & 1) * 8, i * 2 + (lane >> 4),
                       a_bytes));
        for (int n = 0; n < COLUMNS; n += 2) {
            ldmatrix(b, at(b_base, n * 8 + (lane >> 4) * 8 + (lane & 7),
                           i * 2 + ((lane >> 3) & 1), b_bytes));
            BF16::mma(c[n], a, b[0], b[1]);
            BF16::mma(c[n + 1], a, b[2], b[3]);
        }
    }
}

// Write a 16-row group held like c in `multiply` as BF16 rows, from column 8 * `first` on.
template <int COLUMNS>
__device__ __forceinline__ void put(uint32_t base, int row, int row_bytes, float (&c)[COLUMNS][4],
                                    int first = 0) {
    const int g = (threadIdx.x & 31) >> 2, j = threadIdx.x & 3;
    for (int n = 0; n < COLUMNS; n++)
        for (int h = 0; h < 2; h++) {
            const uint32_t to = at(base, row + g + h * 8, first + n, row_bytes) + j * 4;
            const uint32_t value = BF16::pack(c[n][2 * h], c[n][2 * h + 1]);
            asm volatile("st.shared.u32 [%0], %1;" ::"r"(to), "r"(value));
        }
}

__global__ void prepare(Args a) {
    static constexpr int ROW = D * 2, SQUARE = CHUNK * CHUNK * 2, SMALL = CHUNK * 2;
    // K is only needed for the first product. After that its memory is used again.
    __shared__ union __align__(16) {
        char keys[CHUNK * ROW];
        struct { float lower[CHUNK][CHUNK], inverse[CHUNK][CHUNK]; } solve;
    } memory;
    __shared__ float decay[CHUNK], beta[CHUNK];
    auto& lower = memory.solve.lower;
    auto& inverse = memory.solve.inverse;
    const uint32_t k = shared_address(memory.keys);
    const int t = threadIdx.x, lane = t & 31, g = lane >> 2, j = lane & 3, warp = t >> 5;
    const int head = blockIdx.y % a.heads, first = blockIdx.x * CHUNK;
    const size_t batch = blockIdx.y / a.heads, table = batch * a.tokens * a.heads * D * 2;

    fetch<CHUNK * 2>(k, a.k + table, a, head, first, 0, D / 8);
    copy_commit();
    load_gates(decay, beta, a, batch, head, first);
    copy_wait<0>();
    __syncthreads();

    // k_t . k_s for all pairs in the chunk. Each warp owns 16 of the 32 rows.
    float kk[CHUNK / 8][4] = {};
    multiply<CHUNK / 8, D / 16>(kk, k, warp * 16, ROW, k, ROW);
    __syncthreads();  // everyone is done with K
    for (int n = 0; n < CHUNK / 8; n++)
        for (int r = 0; r < 4; r++) {
            const int row = warp * 16 + g + (r >> 1) * 8, column = n * 8 + j * 2 + (r & 1);
            lower[row][column] =
                column < row ? beta[row] * expf(decay[row] - decay[column]) * kk[n][r] : 0.0f;
        }
    __syncthreads();

    // Invert I + L. Each column of the inverse is a separate job: solve from the top down.
    if (t < CHUNK) {
        // Fully unrolled, so y lives in registers and the reads of `lower` overlap.
        float y[CHUNK];
#pragma unroll
        for (int row = 0; row < CHUNK; row++) {
            float value = row == t ? 1.0f : 0.0f;
#pragma unroll
            for (int s = 0; s < row; s++) value -= lower[row][s] * y[s];
            inverse[row][t] = y[row] = value;
        }
    }
    __syncthreads();

    char* to = a.prepared + ((size_t)blockIdx.y * a.chunks + blockIdx.x) * PREPARED;
    if (t < CHUNK) ((float*)(to + SQUARE))[t] = decay[t];
    for (int n = 0; n < CHUNK / 8; n++)
        for (int h = 0; h < 2; h++) {
            const int row = warp * 16 + g + h * 8, column = n * 8 + j * 2;
            *(uint32_t*)(to + row * SMALL + column * 2) =
                BF16::pack(inverse[row][column] * beta[column],
                           inverse[row][column + 1] * beta[column + 1]);
        }
}

// A 16-row group of 32-bit results, as BF16 and in the shape `mma` wants on its left side.
__device__ __forceinline__ void as_left(uint32_t (&a)[4], const float (&c0)[4],
                                        const float (&c1)[4]) {
    a[0] = BF16::pack(c0[0], c0[1]), a[1] = BF16::pack(c0[2], c0[3]);
    a[2] = BF16::pack(c1[0], c1[1]), a[3] = BF16::pack(c1[2], c1[3]);
}

// c += A B^T with A in registers as [16, 8 * LEFT] and B in shared memory as [CHUNK, 8 * LEFT].
template <int LEFT>
__device__ __forceinline__ void multiply_held(float (&c)[CHUNK / 8][4], const float (&a)[LEFT][4],
                                              uint32_t b_base, int b_bytes) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int i = 0; i < LEFT / 2; i++) {
        uint32_t left[4], b[4];
        as_left(left, a[2 * i], a[2 * i + 1]);
#pragma unroll
        for (int n = 0; n < CHUNK / 8; n += 2) {
            ldmatrix(b, at(b_base, n * 8 + (lane >> 4) * 8 + (lane & 7),
                           i * 2 + ((lane >> 3) & 1), b_bytes));
            BF16::mma(c[n], left, b[0], b[1]);
            BF16::mma(c[n + 1], left, b[2], b[3]);
        }
    }
}

// Everything here is on its side: S^T, R^T, X^T. Then the result of one product is already laid
// out across the threads as the left side of the next, so S, R and X never leave the registers.
// Each warp owns 16 of the 128 columns of S and never needs the others. K and Q are the only big
// things in shared memory, so one block can do a whole head and loads them just once.
__global__ void stream(Args a) {
    static constexpr int ROW = D * 2, SMALL = CHUNK * 2, TOKENS8 = CHUNK / 8;
    // K, Q, Fix and log d. Two sets: the next chunk loads while this one is worked on. V is
    // finished with halfway through a chunk, so one copy is enough. G is made on the spot.
    static constexpr int SET = CHUNK * (2 * ROW + SMALL + 4);
    __shared__ __align__(16) char memory[2 * SET + CHUNK * (ROW + SMALL)];
    const uint32_t base = shared_address(memory), values = base + 2 * SET,
                   lookup = values + CHUNK * ROW;  // V and G
    const int t = threadIdx.x, lane = t & 31, g = lane >> 2, j = lane & 3, warp = t >> 5;
    const int chain = blockIdx.x, head = chain % a.heads;
    const size_t batch = chain / a.heads, table = batch * a.tokens * a.heads * D * 2;

    auto start_loading = [&](int chunk) {
        if (chunk < a.chunks) {
            const uint32_t k = base + (chunk & 1) * SET, q = k + CHUNK * ROW, fix = q + CHUNK * ROW;
            const char* from = a.prepared + ((size_t)chain * a.chunks + chunk) * PREPARED;
            fetch<THREADS>(k, a.k + table, a, head, chunk * CHUNK, 0, D / 8);
            fetch<THREADS>(q, a.q + table, a, head, chunk * CHUNK, 0, D / 8);
            for (int i = t; i < CHUNK * (SMALL / 16); i += THREADS)
                copy_async(at(fix, i / (SMALL / 16), i % (SMALL / 16), SMALL), from + i * 16, 16);
            if (t < CHUNK / 4)
                copy_async(fix + CHUNK * SMALL + t * 16, from + CHUNK * SMALL + t * 16, 16);
        }
        copy_commit();
    };

    auto start_values = [&](int chunk) {
        if (chunk < a.chunks)
            fetch<THREADS>(values, a.v + table, a, head, chunk * CHUNK, 0, D / 8);
        copy_commit();
    };

    // state[n] holds S rows 8n + 2j, 8n + 2j + 1 of columns g (first two) and g + 8 (last two).
    float state[D / 8][4];
    const int channel = warp * 16 + g;
    const size_t state_at = (size_t)chain * D * D;
#pragma unroll
    for (int n = 0; n < D / 8; n++)
#pragma unroll
        for (int r = 0; r < 4; r++) {
            const int row = n * 8 + j * 2 + (r & 1), column = channel + (r >> 1) * 8;
            state[n][r] = a.state_in ? a.state_in[state_at + row * D + column] : 0.0f;
        }
    start_loading(0);
    start_values(0);

    for (int chunk = 0; chunk < a.chunks; chunk++) {
        const uint32_t k = base + (chunk & 1) * SET, q = k + CHUNK * ROW, fix = q + CHUNK * ROW;
        const float* decay = (const float*)(memory + (chunk & 1) * SET + CHUNK * (2 * ROW + SMALL));
        const int token0 = chunk * CHUNK + j * 2;
        const size_t row_values = (size_t)a.heads * D;
        const size_t cell0 = ((size_t)token0 * a.heads + head) * D + channel;

        // This chunk has arrived, and all warps are done with the last one.
        copy_wait<0>();
        __syncthreads();
        start_loading(chunk + 1);

        // G. Each warp makes 16 rows (tokens of Q) by 8 columns (tokens of K).
        const int g_row = (warp & 1) * 16, g_block = warp >> 1;
        float qk[1][4] = {};
#pragma unroll
        for (int i = 0; i < D / 16; i += 2) {
            uint32_t b[4];
            ldmatrix(b, at(k, g_block * 8 + (lane & 7), i * 2 + (lane >> 3), ROW));
#pragma unroll
            for (int s = 0; s < 2; s++) {
                uint32_t left[4];
                ldmatrix(left, at(q, g_row + (lane & 7) + ((lane >> 3) & 1) * 8,
                                  (i + s) * 2 + (lane >> 4), ROW));
                BF16::mma(qk[0], left, b[2 * s], b[2 * s + 1]);
            }
        }
#pragma unroll
        for (int r = 0; r < 4; r++) {
            const int row = g_row + g + (r >> 1) * 8, column = g_block * 8 + j * 2 + (r & 1);
            qk[0][r] *= column <= row ? expf(decay[row] - decay[column]) : 0.0f;
        }
        put<1>(lookup, g_row, SMALL, qk, g_block);

        // R = V - d K S0, then X = Fix R.
        float x[TOKENS8][4] = {}, found[TOKENS8][4] = {};
        {
            float wrong[TOKENS8][4] = {};
            multiply_held(wrong, state, k, ROW);
#pragma unroll
            for (int n = 0; n < TOKENS8; n++)
#pragma unroll
                for (int r = 0; r < 4; r++) {
                    const int token = n * 8 + j * 2 + (r & 1), from = channel + (r >> 1) * 8;
                    uint16_t v;
                    asm volatile("ld.shared.u16 %0, [%1];"
                                 : "=h"(v)
                                 : "r"(at(values, token, from / 8, ROW) + (from & 7) * 2));
                    wrong[n][r] = from_bf16(v) - expf(decay[token]) * wrong[n][r];
                }
            multiply_held(x, wrong, fix, SMALL);
        }
        __syncthreads();  // G is complete, and V has been read
        start_values(chunk + 1);

        // Out = scale (d Q S0 + G X).
        multiply_held(found, state, q, ROW);
#pragma unroll
        for (int n = 0; n < TOKENS8; n++)
#pragma unroll
            for (int r = 0; r < 4; r++) found[n][r] *= expf(decay[n * 8 + j * 2 + (r & 1)]);
        multiply_held(found, x, lookup, SMALL);
        // The columns of X can nearly cancel in G X, for example when a key repeats. So also add what
        // rounding X to BF16 dropped. Without this the error is about 1.5x larger in that case.
        float dropped[TOKENS8][4];
#pragma unroll
        for (int n = 0; n < TOKENS8; n++)
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const uint32_t two = BF16::pack(x[n][2 * h], x[n][2 * h + 1]);
                dropped[n][2 * h] = x[n][2 * h] - __uint_as_float(two << 16);
                dropped[n][2 * h + 1] = x[n][2 * h + 1] - __uint_as_float(two & 0xffff0000u);
            }
        multiply_held(found, dropped, lookup, SMALL);
        uint16_t* out = (uint16_t*)(a.out + table) + cell0;
#pragma unroll
        for (int n = 0; n < TOKENS8; n++)
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const uint32_t two =
                    BF16::pack(found[n][2 * h] * a.scale, found[n][2 * h + 1] * a.scale);
                const int token = n * 8;
                if (token0 + token < a.tokens) out[token * row_values + h * 8] = (uint16_t)two;
                if (token0 + token + 1 < a.tokens)
                    out[(token + 1) * row_values + h * 8] = (uint16_t)(two >> 16);
            }

        // S = d S0 + K^T (aged X), on its side: S^T = d S0^T + (aged X)^T K.
#pragma unroll
        for (int n = 0; n < TOKENS8; n++)
#pragma unroll
            for (int r = 0; r < 4; r++)
                x[n][r] *= expf(decay[CHUNK - 1] - decay[n * 8 + j * 2 + (r & 1)]);
        const float d = expf(decay[CHUNK - 1]);
#pragma unroll
        for (int n = 0; n < D / 8; n++)
#pragma unroll
            for (int r = 0; r < 4; r++) state[n][r] *= d;
#pragma unroll
        for (int i = 0; i < CHUNK / 16; i++) {
            uint32_t left[4], b[4];
            as_left(left, x[2 * i], x[2 * i + 1]);
#pragma unroll
            for (int n = 0; n < D / 8; n += 2) {
                ldmatrix_transposed(b, at(k, i * 16 + ((lane >> 3) & 1) * 8 + (lane & 7),
                                          n + (lane >> 4), ROW));
                BF16::mma(state[n], left, b[0], b[1]);
                BF16::mma(state[n + 1], left, b[2], b[3]);
            }
        }
    }
#pragma unroll
    for (int n = 0; n < D / 8; n++)
#pragma unroll
        for (int r = 0; r < 4; r++) {
            const int row = n * 8 + j * 2 + (r & 1), column = channel + (r >> 1) * 8;
            a.state_out[state_at + row * D + column] = state[n][r];
        }
}

extern "C" int gated_deltanet(const void* q, const void* k, const void* v, const float* gate,
                              const void* beta, const float* state_in, void* out, float* state_out,
                              void* prepared, int batch, int tokens, int heads, float scale,
                              cudaStream_t stream_) {
    const int chunks = (tokens + CHUNK - 1) / CHUNK;
    Args a{(const char*)q, (const char*)k, (const char*)v, (const char*)beta, gate, state_in,
           (char*)out, state_out, (char*)prepared, tokens, heads, chunks, scale};
    prepare<<<dim3(chunks, batch * heads), CHUNK * 2, 0, stream_>>>(a);
    stream<<<batch * heads, THREADS, 0, stream_>>>(a);
    return cudaGetLastError();
}
