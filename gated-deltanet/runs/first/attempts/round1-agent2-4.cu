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
//   X   = age * (Fix * R)                  the corrections, aged to the end of the chunk
//   out = scale * (d * Q S0 + Mix * R)
//   S   = d * S0 + K^T X
//
// With L(t, s) = beta_t d(t, s) (k_t . k_s) for s < t, and G(t, s) = d(t, s) (q_t . k_s) for s <= t:
//   Fix = (I + L)^-1 beta      Mix = G Fix      age_t = d(end, t)
// All are 32 x 32 and none needs S. Mix is made before it meets R: G (Fix R) would be less math,
// but rounding Fix R to 16 bits first costs too much accuracy when keys repeat.
//
// Step 1, `prepare`: Fix and the running decay for every chunk, all at the same time. Reads no Q.
// Step 2, `stream`: carry S through the chunks in order. The columns of S never meet, so each head
//                   is cut into 2 slices of 64 columns that run side by side. Mix is made here, where
//                   Q is loaded anyway: memory traffic is the limit, not math. K, Q and S share
//                   four pages of shared memory that swap roles, so the next K and Q load early.
#include "tensor_core.h"

static constexpr int CHUNK = 32, D = 128, SLICE = 64, WARPS = 8, THREADS = WARPS * 32;
static constexpr int PREPARED = CHUNK * CHUNK * 2 + CHUNK * 4;  // bytes per chunk

struct Args {
    const char *q, *k, *v, *beta;  // BF16 [batch, tokens, heads, D], beta without D
    const float* gate;             // log(decay) [batch, tokens, heads]
    const float* state_in;         // [batch, heads, D, D] or null for zeros
    char* out;                     // like v
    float* state_out;              // like state_in
    char* prepared;                // per chunk: Fix (BF16, CHUNK x CHUNK), then log d(t, start) (floats)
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

// c += A B for one 16-row group: A's rows start at `row_a`, B is [16 * steps, 8 * columns],
// starting at its column 8 * `first`.
template <int COLUMNS, int STEPS, bool TRANSPOSED_B>
__device__ __forceinline__ void multiply(float (&c)[COLUMNS][4], uint32_t a_base, int row_a,
                                         int a_bytes, uint32_t b_base, int b_bytes, int first = 0) {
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
                                          first + n + (lane >> 4), b_bytes));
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
    static constexpr int ROW = D * 2, SMALL = CHUNK * 2;
    // K is only needed for the first product. After that its memory is used again.
    __shared__ union __align__(16) {
        char inputs[CHUNK * ROW];
        struct { float lower[CHUNK][CHUNK], inverse[CHUNK][CHUNK]; } solve;
    } memory;
    __shared__ float decay[CHUNK], beta[CHUNK];
    auto& lower = memory.solve.lower;
    auto& inverse = memory.solve.inverse;
    const uint32_t k = shared_address(memory.inputs);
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
    multiply<CHUNK / 8, D / 16, true>(kk, k, warp * 16, ROW, k, ROW);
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
    if (t < CHUNK) ((float*)(to + CHUNK * SMALL))[t] = decay[t];
    for (int n = 0; n < CHUNK / 8; n++)
        for (int h = 0; h < 2; h++) {
            const int row = warp * 16 + g + h * 8, column = n * 8 + j * 2;
            *(uint32_t*)(to + row * SMALL + column * 2) =
                BF16::pack(inverse[row][column] * beta[column],
                           inverse[row][column + 1] * beta[column + 1]);
        }
}

__global__ void __launch_bounds__(THREADS, 2) stream(Args a) {
    static constexpr int ROW = D * 2, THIN = SLICE * 2, SMALL = CHUNK * 2;
    static constexpr int N = SLICE / 8 / 2;  // a warp works on half of the slice's columns
    // Four pages of 8 KB: K, Q and the two halves of S. A page is filled again as soon as its
    // contents have been used, so the next K and Q load during most of the chunk before.
    // Fix and the logs of d come in two sets, so they load early too. G has its own place.
    static constexpr int PAGE = CHUNK * ROW, HALF_S = D / 2, HALF_PAGE = PAGE / 2;
    __shared__ __align__(16) char memory[4 * PAGE + 3 * CHUNK * SMALL];
    __shared__ __align__(16) float logs[2][CHUNK];
    const int t = threadIdx.x, lane = t & 31, g = lane >> 2, j = lane & 3, warp = t >> 5;
    const int slice = blockIdx.x, chain = blockIdx.y, head = chain % a.heads;
    const size_t batch = chain / a.heads, table = batch * a.tokens * a.heads * D * 2;
    uint32_t k = shared_address(memory), q = k + PAGE, s_top = k + 2 * PAGE, s_low = k + 3 * PAGE;
    const uint32_t fixes = k + 4 * PAGE, lookup = fixes + 2 * CHUNK * SMALL;

    auto prepared = [&](int chunk) {
        return a.prepared + ((size_t)chain * a.chunks + chunk) * PREPARED;
    };
    auto start_loading = [&](int chunk, uint32_t k_to, uint32_t q_to) {
        if (chunk < a.chunks) {
            fetch<THREADS>(k_to, a.k + table, a, head, chunk * CHUNK, 0, D / 8);
            fetch<THREADS>(q_to, a.q + table, a, head, chunk * CHUNK, 0, D / 8);
            for (int i = t; i < CHUNK * (SMALL / 16); i += THREADS)
                copy_async(at(fixes + (chunk & 1) * CHUNK * SMALL, i / (SMALL / 16),
                              i % (SMALL / 16), SMALL), prepared(chunk) + i * 16, 16);
            if (t < CHUNK / 4)
                copy_async(shared_address(logs[chunk & 1]) + t * 16,
                           prepared(chunk) + CHUNK * SMALL + t * 16, 16);
        }
        copy_commit();
    };

    // S lives in registers in 32 bits: each warp owns 32 of its 128 rows and half of the slice.
    const int rows = (warp & 3) * 32, side0 = (warp >> 2) * N;
    float state[2][N][4];
    const size_t state_at = (size_t)chain * D * D;
    for (int m = 0; m < 2; m++)
        for (int n = 0; n < N; n++)
            for (int r = 0; r < 4; r++) {
                const int row = rows + m * 16 + g + (r >> 1) * 8;
                const int column = slice * SLICE + (side0 + n) * 8 + j * 2 + (r & 1);
                state[m][n][r] = a.state_in ? a.state_in[state_at + row * D + column] : 0.0f;
            }
    start_loading(0, k, q);

    // Warps 0-3 work on K, 4-7 on Q. Each has half of the rows and half of the columns.
    const bool update = warp < 4;
    const int row0 = (warp & 1) * 16, half = ((warp >> 1) & 1) * N;
    for (int chunk = 0; chunk < a.chunks; chunk++) {
        const float* log_d = logs[chunk & 1];
        const uint32_t fix = fixes + (chunk & 1) * CHUNK * SMALL;
        const int token0 = chunk * CHUNK + row0 + g;
        // V goes straight to registers. It arrives while S is multiplied.
        uint32_t v[N][2] = {};
        for (int h = 0; h < 2; h++) {
            const int token = token0 + h * 8;
            if (!update || token >= a.tokens) continue;
            const char* from = a.v + table + ((size_t)token * a.heads + head) * D * 2 + slice * THIN;
            for (int n = 0; n < N; n++) v[n][h] = *(const uint32_t*)(from + (half + n) * 16 + j * 4);
        }
        for (int m = 0; m < 2; m++)
            put<N>(rows < HALF_S ? s_top : s_low, rows % HALF_S + m * 16, THIN, state[m], side0);
        copy_wait<0>();
        __syncthreads();

        // K S0 or Q S0, one half of S after the other.
        float x[N][4] = {};
        const uint32_t left = update ? k : q;
        multiply<N, HALF_S / 16, false>(x, left, row0, ROW, s_top, THIN, half);
        multiply<N, HALF_S / 16, false>(x, left + HALF_S * 2, row0, ROW, s_low, THIN, half);

        // G = d(t, s) (q_t . k_s). Each lookup warp makes a quarter.
        if (!update) {
            const int column0 = ((warp >> 1) & 1) * 16;
            float qk[2][4] = {};
            multiply<2, D / 16, true>(qk, q, row0, ROW, k + column0 * ROW, ROW);
            for (int n = 0; n < 2; n++)
                for (int r = 0; r < 4; r++) {
                    const int row = row0 + g + (r >> 1) * 8, column = column0 + n * 8 + j * 2 + (r & 1);
                    qk[n][r] *= column <= row ? expf(log_d[row] - log_d[column]) : 0.0f;
                }
            put<2>(lookup, row0, SMALL, qk, column0 / 8);
        }
        __syncthreads();  // Q and S have been read: their pages are free
        start_loading(chunk + 1, q, s_low);

        // R = V - d K S0, in the first half of the free page of S.
        const uint32_t right = s_top, correction = s_top + HALF_PAGE;
        for (int h = 0; h < 2; h++) {
            const float d_row = expf(log_d[row0 + g + h * 8]);
            for (int n = 0; n < N; n++) {
                x[n][2 * h] *= d_row, x[n][2 * h + 1] *= d_row;
                if (!update) continue;
                x[n][2 * h] = __uint_as_float(v[n][h] << 16) - x[n][2 * h];
                x[n][2 * h + 1] = __uint_as_float(v[n][h] & 0xffff0000u) - x[n][2 * h + 1];
            }
        }
        // The left side of the next product: Fix (warps 0-3) or Mix (warps 4-7). Mix = G Fix comes
        // out of the matrix unit with the rows and columns already where the next one wants them.
        uint32_t square[CHUNK / 16][4];
        if (update) {
            put<N>(right, row0, THIN, x, half);
            for (int n = 0; n < N; n++)
                for (int r = 0; r < 4; r++) x[n][r] = 0;
            for (int i = 0; i < CHUNK / 16; i++)
                ldmatrix(square[i], at(fix, row0 + (lane & 7) + ((lane >> 3) & 1) * 8,
                                       i * 2 + (lane >> 4), SMALL));
        } else {
            float mixed[CHUNK / 8][4] = {};
            multiply<CHUNK / 8, CHUNK / 16, false>(mixed, lookup, row0, SMALL, fix, SMALL);
            for (int i = 0; i < CHUNK / 16; i++)
                for (int r = 0; r < 4; r++) {
                    const float* pair = mixed[2 * i + (r >> 1)] + (r & 1) * 2;
                    square[i][r] = BF16::pack(pair[0], pair[1]);
                }
        }
        __syncthreads();

        // X = age * (Fix R) (warps 0-3). Out = d Q S0 + Mix R (warps 4-7).
        for (int i = 0; i < CHUNK / 16; i++)
            for (int n = 0; n < N; n += 2) {
                uint32_t b[4];
                ldmatrix_transposed(b, at(right, i * 16 + ((lane >> 3) & 1) * 8 + (lane & 7),
                                          half + n + (lane >> 4), THIN));
                BF16::mma(x[n], square[i], b[0], b[1]);
                BF16::mma(x[n + 1], square[i], b[2], b[3]);
            }
        if (update) {
            for (int h = 0; h < 2; h++) {
                const float age = expf(log_d[CHUNK - 1] - log_d[row0 + g + h * 8]);
                for (int n = 0; n < N; n++) x[n][2 * h] *= age, x[n][2 * h + 1] *= age;
            }
            // X gets its own place, so nobody has to wait until R has been read.
            put<N>(correction, row0, THIN, x, half);
        }
        for (int h = 0; h < 2; h++) {
            const int token = token0 + h * 8;
            if (update || token >= a.tokens) continue;
            char* to = a.out + table + ((size_t)token * a.heads + head) * D * 2 + slice * THIN;
            for (int n = 0; n < N; n++)
                *(uint32_t*)(to + (half + n) * 16 + j * 4) =
                    BF16::pack(x[n][2 * h] * a.scale, x[n][2 * h + 1] * a.scale);
        }
        __syncthreads();

        // S = d S0 + K^T X. A is K on its side: rows are channels, columns are tokens.
        const float d = expf(log_d[CHUNK - 1]);
        for (int m = 0; m < 2; m++) {
            for (int n = 0; n < N; n++)
                for (int r = 0; r < 4; r++) state[m][n][r] *= d;
            for (int i = 0; i < CHUNK / 16; i++) {
                // Blocks by lane group: (rows 0-7, tokens 0-7), (8-15, 0-7), (0-7, 8-15), (8-15, 8-15)
                uint32_t kt[4], b[4];
                ldmatrix_transposed(kt, at(k, i * 16 + (lane >> 4) * 8 + (lane & 7),
                                          (rows + m * 16) / 8 + ((lane >> 3) & 1), ROW));
                for (int n = 0; n < N; n += 2) {
                    ldmatrix_transposed(b, at(correction, i * 16 + ((lane >> 3) & 1) * 8 + (lane & 7),
                                              side0 + n + (lane >> 4), THIN));
                    BF16::mma(state[m][n], kt, b[0], b[1]);
                    BF16::mma(state[m][n + 1], kt, b[2], b[3]);
                }
            }
        }
        __syncthreads();  // K and X have been read: S goes in their pages next

        const uint32_t old_k = k, old_top = s_top;
        k = q, q = s_low, s_top = old_k, s_low = old_top;
    }
    for (int m = 0; m < 2; m++)
        for (int n = 0; n < N; n++)
            for (int r = 0; r < 4; r++) {
                const int row = rows + m * 16 + g + (r >> 1) * 8;
                const int column = slice * SLICE + (side0 + n) * 8 + j * 2 + (r & 1);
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
