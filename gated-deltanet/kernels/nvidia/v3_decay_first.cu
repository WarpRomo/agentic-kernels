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
//   X   = Fix * R                          the correction to store, aged to the end of the chunk
//   out = scale * (d * Q S0 + Mix * R)
//   S   = d * S0 + K^T X
//
// With L(t, s) = beta_t d(t, s) (k_t . k_s) for s < t, and G(t, s) = d(t, s) (q_t . k_s) for s <= t:
//   Fix(t, s) = d(end, t) (I + L)^-1(t, s) beta_s      Mix = G (I + L)^-1 beta
// Both are 32 x 32 and neither needs S.
//
// Step 1, `prepare`: Fix, Mix and d for every chunk, all at the same time.
// Step 2, `stream`: carry S through the chunks in order. The columns of S never meet, so each head
//                   is cut into 4 slices of 32 columns that run side by side.
#include "tensor_core.h"

static constexpr int CHUNK = 32, D = 128, SLICE = 32, WARPS = 4, THREADS = WARPS * 32;
static constexpr int PREPARED = 2 * CHUNK * CHUNK * 2 + CHUNK * 4;  // bytes per chunk
static constexpr int GROUPS = CHUNK / 32;  // 16-row groups of K (or Q) per warp in `stream`

struct Args {
    const char *q, *k, *v, *beta;  // BF16 [batch, tokens, heads, D], beta without D
    const float* gate;             // log(decay) [batch, tokens, heads]
    const float* state_in;         // [batch, heads, D, D] or null for zeros
    char* out;                     // like v
    float* state_out;              // like state_in
    char* prepared;                // per chunk: Fix and Mix (BF16, CHUNK x CHUNK), then d (floats)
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

// c += A B for one 16-row group: A's rows start at `row_a`, B is [16 * steps, 8 * columns].
template <int COLUMNS, int STEPS, bool TRANSPOSED_B>
__device__ __forceinline__ void multiply(float (&c)[COLUMNS][4], uint32_t a_base, int row_a,
                                         int a_bytes, uint32_t b_base, int b_bytes) {
    const int lane = threadIdx.x & 31;
    for (int i = 0; i < STEPS; i++) {
        uint32_t a[4], b[4];
        ldmatrix(a, at(a_base, row_a + (lane & 7) + ((lane >> 3) & 1) * 8, i * 2 + (lane >> 4),
                       a_bytes));
        for (int n = 0; n < COLUMNS; n += 2) {
            if (TRANSPOSED_B)  // B is stored as [column, step]
                ldmatrix(b, at(b_base, n * 8 + (lane >> 4) * 8 + (lane & 7),
                               i * 2 + ((lane >> 3) & 1), b_bytes));
            else
                ldmatrix_transposed(b, at(b_base, i * 16 + ((lane >> 3) & 1) * 8 + (lane & 7),
                                          n + (lane >> 4), b_bytes));
            BF16::mma(c[n], a, b[0], b[1]);
            BF16::mma(c[n + 1], a, b[2], b[3]);
        }
    }
}

// Write a 16-row group held like c in `multiply` as BF16 rows.
template <int COLUMNS>
__device__ __forceinline__ void put(uint32_t base, int row, int row_bytes, float (&c)[COLUMNS][4]) {
    const int g = (threadIdx.x & 31) >> 2, j = threadIdx.x & 3;
    for (int n = 0; n < COLUMNS; n++)
        for (int h = 0; h < 2; h++) {
            const uint32_t to = at(base, row + g + h * 8, n, row_bytes) + j * 4;
            const uint32_t value = BF16::pack(c[n][2 * h], c[n][2 * h + 1]);
            asm volatile("st.shared.u32 [%0], %1;" ::"r"(to), "r"(value));
        }
}

__global__ void prepare(Args a) {
    static constexpr int ROW = D * 2, SQUARE = CHUNK * CHUNK * 2, SMALL = CHUNK * 2;
    // K and Q are only needed for the first products. After that their memory is used again.
    __shared__ union __align__(16) {
        char inputs[2 * CHUNK * ROW];
        struct { float lower[CHUNK][CHUNK], inverse[CHUNK][CHUNK]; } solve;
    } memory;
    __shared__ __align__(16) char squares[2 * SQUARE];
    __shared__ float decay[CHUNK], beta[CHUNK];
    auto& lower = memory.solve.lower;
    auto& inverse = memory.solve.inverse;
    const uint32_t k = shared_address(memory.inputs), q = k + CHUNK * ROW,
                   mix = shared_address(squares), fix = mix + SQUARE;
    const int t = threadIdx.x, lane = t & 31, g = lane >> 2, j = lane & 3, warp = t >> 5;
    const int head = blockIdx.y % a.heads, first = blockIdx.x * CHUNK;
    const size_t batch = blockIdx.y / a.heads, table = batch * a.tokens * a.heads * D * 2;

    fetch<CHUNK * 2>(k, a.k + table, a, head, first, 0, D / 8);
    fetch<CHUNK * 2>(q, a.q + table, a, head, first, 0, D / 8);
    copy_commit();
    load_gates(decay, beta, a, batch, head, first);
    copy_wait<0>();
    __syncthreads();

    // k_t . k_s and q_t . k_s for all pairs in the chunk. Each warp owns 16 of the 64 rows.
    float kk[CHUNK / 8][4] = {}, qk[CHUNK / 8][4] = {};
    multiply<CHUNK / 8, D / 16, true>(kk, k, warp * 16, ROW, k, ROW);
    multiply<CHUNK / 8, D / 16, true>(qk, q, warp * 16, ROW, k, ROW);
    __syncthreads();  // everyone is done with K and Q
    for (int n = 0; n < CHUNK / 8; n++)
        for (int r = 0; r < 4; r++) {
            const int row = warp * 16 + g + (r >> 1) * 8, column = n * 8 + j * 2 + (r & 1);
            const float d = column <= row ? expf(decay[row] - decay[column]) : 0.0f;
            lower[row][column] = column < row ? beta[row] * d * kk[n][r] : 0.0f;
            qk[n][r] *= d;
        }
    put<CHUNK / 8>(mix, warp * 16, SMALL, qk);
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
    float c[CHUNK / 8][4];
    for (int n = 0; n < CHUNK / 8; n++)
        for (int r = 0; r < 4; r++)
        {
            const int row = warp * 16 + g + (r >> 1) * 8, column = n * 8 + j * 2 + (r & 1);
            c[n][r] = inverse[row][column] * beta[column];
        }
    put<CHUNK / 8>(fix, warp * 16, SMALL, c);  // not aged yet, which is what Mix needs
    __syncthreads();
    float mixed[CHUNK / 8][4] = {};
    multiply<CHUNK / 8, CHUNK / 16, false>(mixed, mix, warp * 16, SMALL, fix, SMALL);

    char* to = a.prepared + ((size_t)blockIdx.y * a.chunks + blockIdx.x) * PREPARED;
    if (t < CHUNK) ((float*)(to + 2 * SQUARE))[t] = expf(decay[t]);
    for (int n = 0; n < CHUNK / 8; n++)
        for (int h = 0; h < 2; h++) {
            const int row = warp * 16 + g + h * 8;
            const size_t offset = row * SMALL + n * 16 + j * 4;
            const float age = expf(decay[CHUNK - 1] - decay[row]);
            *(uint32_t*)(to + offset) = BF16::pack(c[n][2 * h] * age, c[n][2 * h + 1] * age);
            *(uint32_t*)(to + SQUARE + offset) = BF16::pack(mixed[n][2 * h], mixed[n][2 * h + 1]);
        }
}

__global__ void stream(Args a) {
    static constexpr int ROW = D * 2, THIN = SLICE * 2, SMALL = CHUNK * 2, N = SLICE / 8;
    // K, Fix, V and d come in two sets, so the next chunk loads while this one is worked on. Q and
    // Mix are finished with earlier, so one set is enough.
    static constexpr int SET = CHUNK * (ROW + SMALL + THIN + 4), LOOKUP = CHUNK * (ROW + SMALL);
    __shared__ __align__(16) char memory[2 * SET + LOOKUP + D * THIN + CHUNK * THIN];
    const uint32_t base = shared_address(memory), q = base + 2 * SET, mix = q + CHUNK * ROW,
                   state16 = q + LOOKUP, work = state16 + D * THIN;
    const int t = threadIdx.x, lane = t & 31, g = lane >> 2, j = lane & 3, warp = t >> 5;
    const int slice = blockIdx.x, chain = blockIdx.y, head = chain % a.heads;
    const size_t batch = chain / a.heads, table = batch * a.tokens * a.heads * D * 2;

    auto prepared = [&](int chunk) {
        return a.prepared + ((size_t)chain * a.chunks + chunk) * PREPARED;
    };
    auto fetch_square = [&](uint32_t to, int chunk, int which) {
        const char* from = prepared(chunk) + which * CHUNK * SMALL;
        for (int i = t; i < CHUNK * (SMALL / 16); i += THREADS)
            copy_async(at(to, i / (SMALL / 16), i % (SMALL / 16), SMALL), from + i * 16, 16);
    };
    auto start_update = [&](int chunk) {
        if (chunk < a.chunks) {
            const uint32_t k = base + (chunk & 1) * SET;
            fetch<THREADS>(k, a.k + table, a, head, chunk * CHUNK, 0, D / 8);
            fetch_square(k + CHUNK * ROW, chunk, 0);
            fetch<THREADS>(k + CHUNK * (ROW + SMALL), a.v + table, a, head, chunk * CHUNK,
                           slice * THIN / 16, THIN / 16);
            if (t < CHUNK / 4)
                copy_async(k + CHUNK * (ROW + SMALL + THIN) + t * 16,
                           prepared(chunk) + 2 * CHUNK * SMALL + t * 16, 16);
        }
        copy_commit();
    };
    auto start_lookup = [&](int chunk) {
        if (chunk < a.chunks) {
            fetch<THREADS>(q, a.q + table, a, head, chunk * CHUNK, 0, D / 8);
            fetch_square(mix, chunk, 1);
        }
        copy_commit();
    };

    // S lives in registers in 32 bits: each warp owns 32 of its 128 rows.
    float state[2][N][4];
    const size_t state_at = (size_t)chain * D * D;
    for (int m = 0; m < 2; m++)
        for (int n = 0; n < N; n++)
            for (int r = 0; r < 4; r++) {
                const int row = warp * 32 + m * 16 + g + (r >> 1) * 8;
                const int column = slice * SLICE + n * 8 + j * 2 + (r & 1);
                state[m][n][r] = a.state_in ? a.state_in[state_at + row * D + column] : 0.0f;
            }
    start_update(0);
    start_lookup(0);

    for (int chunk = 0; chunk < a.chunks; chunk++) {
        const uint32_t k = base + (chunk & 1) * SET, fix = k + CHUNK * ROW, v = fix + CHUNK * SMALL;
        const float* decay = (const float*)(memory + (chunk & 1) * SET + CHUNK * (ROW + SMALL + THIN));
        const int half = (warp & 1) * CHUNK / 2;  // first row of K or Q this warp works on
        for (int m = 0; m < 2; m++) put<N>(state16, warp * 32 + m * 16, THIN, state[m]);
        copy_wait<0>();
        __syncthreads();
        start_update(chunk + 1);

        // K S0 (warps 0 and 1) and Q S0 (warps 2 and 3).
        float read[GROUPS][N][4] = {};
        for (int m = 0; m < GROUPS; m++)
            multiply<N, D / 16, false>(read[m], warp < 2 ? k : q, half + m * 16, ROW, state16, THIN);
        for (int m = 0; m < GROUPS; m++) {
            for (int h = 0; h < 2; h++) {
                const int row = half + m * 16 + g + h * 8;
                const float d = decay[row];
                for (int n = 0; n < N; n++) {
                    float2 value = {0, 0};
                    if (warp < 2) {
                        uint32_t bits;
                        asm volatile("ld.shared.u32 %0, [%1];"
                                     : "=r"(bits) : "r"(at(v, row, n, THIN) + j * 4));
                        value = {__uint_as_float(bits << 16), __uint_as_float(bits & 0xffff0000u)};
                    }
                    for (int side = 0; side < 2; side++) {
                        float& x = read[m][n][2 * h + side];
                        x *= d;
                        if (warp < 2) x = (side ? value.y : value.x) - x;  // R
                    }
                }
            }
            if (warp < 2) put<N>(work, half + m * 16, THIN, read[m]);
        }
        __syncthreads();

        // X = Fix R (warps 0 and 1). Out = d Q S0 + Mix R (warps 2 and 3).
        for (int m = 0; m < GROUPS; m++) {
            if (warp < 2)
                for (int n = 0; n < N; n++)
                    for (int r = 0; r < 4; r++) read[m][n][r] = 0;
            multiply<N, CHUNK / 16, false>(read[m], warp < 2 ? fix : mix, half + m * 16, SMALL, work, THIN);
        }
        __syncthreads();
        for (int m = 0; m < GROUPS; m++) {
            if (warp < 2) {
                put<N>(work, half + m * 16, THIN, read[m]);
            } else {
                for (int h = 0; h < 2; h++) {
                    const int token = chunk * CHUNK + half + m * 16 + g + h * 8;
                    if (token >= a.tokens) continue;
                    const size_t to = table + ((size_t)token * a.heads + head) * D * 2;
                    for (int n = 0; n < N; n++)
                        *(uint32_t*)(a.out + to + slice * THIN + n * 16 + j * 4) = BF16::pack(
                            read[m][n][2 * h] * a.scale, read[m][n][2 * h + 1] * a.scale);
                }
            }
        }
        __syncthreads();
        start_lookup(chunk + 1);

        // S = d S0 + K^T X. A is K on its side: rows are channels, columns are tokens.
        const float d = decay[CHUNK - 1];
        for (int m = 0; m < 2; m++) {
            for (int n = 0; n < N; n++)
                for (int r = 0; r < 4; r++) state[m][n][r] *= d;
            for (int i = 0; i < CHUNK / 16; i++) {
                // Blocks by lane group: (rows 0-7, tokens 0-7), (8-15, 0-7), (0-7, 8-15), (8-15, 8-15)
                uint32_t x[4], b[4];
                ldmatrix_transposed(x, at(k, i * 16 + (lane >> 4) * 8 + (lane & 7),
                                          (warp * 32 + m * 16) / 8 + ((lane >> 3) & 1), ROW));
                for (int n = 0; n < N; n += 2) {
                    ldmatrix_transposed(b, at(work, i * 16 + ((lane >> 3) & 1) * 8 + (lane & 7),
                                              n + (lane >> 4), THIN));
                    BF16::mma(state[m][n], x, b[0], b[1]);
                    BF16::mma(state[m][n + 1], x, b[2], b[3]);
                }
            }
        }
        __syncthreads();
    }
    for (int m = 0; m < 2; m++)
        for (int n = 0; n < N; n++)
            for (int r = 0; r < 4; r++) {
                const int row = warp * 32 + m * 16 + g + (r >> 1) * 8;
                const int column = slice * SLICE + n * 8 + j * 2 + (r & 1);
                a.state_out[state_at + row * D + column] = state[m][n][r];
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
    stream<<<dim3(D / SLICE, batch * heads), THREADS, 0, stream_>>>(a);
    return cudaGetLastError();
}
