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
//   x_t = beta_t (R_t - sum over s < t of C(t, s) x_s)       C(t, s) = d(t, s) (k_t . k_s)
//   out = scale * (d * Q S0 + G X)                           G(t, s) = d(t, s) (q_t . k_s), s <= t
//   S   = d * S0 + K^T (X aged to the end of the chunk)
//
// Only C and G link tokens of one chunk. X is solved in two halves of 16 tokens: the first half,
// its effect on the second, then the second. Each half needs only a small 16 x 16 inverse.
//
// Everything happens in one pass, so K and Q are read from GPU memory once and nothing is stored
// in between: memory traffic, not math, is what limits this kernel.
//
// The columns of S never meet, so each warp owns 16 of them, and works on everything on its side:
//   S^T K^T -> R^T,   R^T Inverse^T -> X^T,   X^T K -> S^T
// Each result then already sits where the next multiply wants its left input, so S, R and X never
// leave the registers. Shared memory only holds K, Q and what links the tokens.
#include "tensor_core.h"

static constexpr int CHUNK = 32, HALF = CHUNK / 2, D = 128;
static constexpr int SLICE = 64, WARPS = SLICE / 16, THREADS = WARPS * 32;  // a block: 64 columns
static constexpr int ROW = D * 2, SMALL = CHUNK * 2;  // bytes per row of K or Q, and of C or G
static constexpr int TOKENS8 = CHUNK / 8, KEYS8 = D / 8;
static_assert(WARPS >= 4, "the four products that link tokens go to four warps");

struct Args {
    const char *q, *k, *v, *beta;  // BF16 [batch, tokens, heads, D], beta without D
    const float* gate;             // log(decay) [batch, tokens, heads]
    const float* state_in;         // [batch, heads, D, D] or null for zeros
    char* out;                     // like v
    float* state_out;              // like state_in
    int tokens, heads, chunks;
    float scale;
};

__device__ __forceinline__ float from_bf16(uint16_t x) { return __uint_as_float((uint32_t)x << 16); }

// Address of 16-byte piece `piece` of row `row`. The XOR spreads rows over memory banks.
__device__ __forceinline__ uint32_t at(uint32_t base, int row, int piece, int row_bytes) {
    return base + row * row_bytes + ((piece ^ (row & (row_bytes / 16 - 1) & 7)) << 4);
}

// Fetch rows [first, first + CHUNK) of a [tokens, heads, D] table. Rows past the end are zeros.
__device__ __forceinline__ void fetch(uint32_t to, const char* table, const Args& a, int head,
                                      int first) {
    for (int i = threadIdx.x; i < CHUNK * (ROW / 16); i += THREADS) {
        const int row = i / (ROW / 16), piece = i % (ROW / 16);
        const bool real = first + row < a.tokens;
        const size_t from = ((size_t)(real ? first + row : 0) * a.heads + head) * ROW;
        copy_async(at(to, row, piece, ROW), table + from + piece * 16, real ? 16 : 0);
    }
}

// A 16 x 16 left input made from two neighbouring 16 x 8 results, without leaving the registers.
__device__ __forceinline__ void as_left(uint32_t (&a)[4], const float (&c0)[4],
                                        const float (&c1)[4]) {
    a[0] = BF16::pack(c0[0], c0[1]), a[1] = BF16::pack(c0[2], c0[3]);
    a[2] = BF16::pack(c1[0], c1[1]), a[3] = BF16::pack(c1[2], c1[3]);
}

// c += A B^T for one 16-column step of A. B has a row per token; only token groups (of 8)
// [from, to) are computed.
__device__ __forceinline__ void add_step(float (&c)[TOKENS8][4], const uint32_t (&a)[4],
                                         uint32_t b_base, int b_bytes, int step, int from, int to) {
    const int lane = threadIdx.x & 31;
    for (int n = from; n < to; n += 2) {
        uint32_t b[4];
        ldmatrix(b, at(b_base, n * 8 + (lane >> 4) * 8 + (lane & 7), step * 2 + ((lane >> 3) & 1),
                       b_bytes));
        BF16::mma(c[n], a, b[0], b[1]);
        BF16::mma(c[n + 1], a, b[2], b[3]);
    }
}

// C, G and the inverses for one chunk. Warps 0 and 1 make C, warps 2 and 3 make G, each for 16
// tokens. `links` gets C (negated) below the two diagonal 16 x 16 blocks, and in those blocks
// the inverse of I + beta C, times beta. What lies above the blocks is never read.
__device__ __forceinline__ void link_tokens(uint32_t links, uint32_t lookup, uint32_t k, uint32_t q,
                                            float (*lower)[HALF][HALF], const float* log_decay,
                                            const float* beta) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, j = lane & 3;
    if (warp < 4) {
        const bool is_c = warp < 2;
        const int half = warp & 1, row0 = half * HALF;
        // The first 16 tokens can't see the last 16, so that quarter is skipped.
        const int groups = half ? TOKENS8 : TOKENS8 / 2;
        float c[TOKENS8][4] = {};
        for (int i = 0; i < D / 16; i++) {
            uint32_t left[4];
            ldmatrix(left, at(is_c ? k : q, row0 + (lane & 7) + ((lane >> 3) & 1) * 8,
                              i * 2 + (lane >> 4), ROW));
            add_step(c, left, k, ROW, i, 0, TOKENS8 / 2);
            if (half) add_step(c, left, k, ROW, i, TOKENS8 / 2, TOKENS8);
        }
        for (int n = 0; n < groups; n++)
            for (int h = 0; h < 2; h++) {
                const int row = row0 + g + h * 8, column = n * 8 + j * 2;
                float pair[2];
                for (int e = 0; e < 2; e++) {
                    const int s = column + e;
                    pair[e] = s <= row ? c[n][2 * h + e] * expf(log_decay[row] - log_decay[s]) : 0.0f;
                }
                if (is_c && n / 2 == half) {  // inside a diagonal block: keep 32 bits to invert
                    lower[half][row - row0][column - row0] = beta[row] * pair[0];
                    lower[half][row - row0][column - row0 + 1] = beta[row] * pair[1];
                    continue;
                }
                const float sign = is_c ? -1.0f : 1.0f;
                const uint32_t to = at(is_c ? links : lookup, row, n, SMALL) + j * 4;
                const uint32_t value = BF16::pack(sign * pair[0], sign * pair[1]);
                asm volatile("st.shared.u32 [%0], %1;" ::"r"(to), "r"(value));
            }
    }
    __syncthreads();
    // Invert both blocks at once. Each lane solves one column of one block from the top down.
    if (warp == 0) {
        const int half = lane / HALF, column = lane % HALF;
        const float scale = beta[lane];
        // Fully unrolled, so y lives in registers and the reads of `lower` overlap.
        float y[HALF];
#pragma unroll
        for (int row = 0; row < HALF; row++) {
            float value = row == column ? 1.0f : 0.0f;
#pragma unroll
            for (int s = 0; s < row; s++) value -= lower[half][row][s] * y[s];
            y[row] = value;
            const uint32_t to = at(links, half * HALF + row, lane / 8, SMALL) + (lane % 8) * 2;
            const uint32_t rounded = BF16::pack(value * scale, 0.0f);
            asm volatile("st.shared.u16 [%0], %1;" ::"r"(to), "r"((uint16_t)rounded));
        }
    }
}

__global__ void stream(Args a) {
    // K and the gates come in two sets, so the next chunk loads while this one is worked on. Q is
    // finished with earlier, so one copy is enough.
    __shared__ __align__(16) char keys[2][CHUNK * ROW], queries[CHUNK * ROW];
    __shared__ __align__(16) char links_memory[CHUNK * SMALL], lookup_memory[CHUNK * SMALL];
    __shared__ float lower[2][HALF][HALF], log_decays[2][CHUNK], betas[2][CHUNK];
    const uint32_t q = shared_address(queries), links = shared_address(links_memory),
                   lookup = shared_address(lookup_memory);
    const int t = threadIdx.x, lane = t & 31, g = lane >> 2, j = lane & 3, warp = t >> 5;
    const int chain = blockIdx.y, head = chain % a.heads;
    const size_t batch = chain / a.heads, start = batch * a.tokens * a.heads, table = start * ROW;
    // This thread's values: column + 8 * (r >> 1) of S, V and out, for register r of a result.
    const int column = blockIdx.x * SLICE + warp * 16 + g;

    auto start_keys = [&](int chunk) {
        if (chunk < a.chunks)
            fetch(shared_address(keys[chunk & 1]), a.k + table, a, head, chunk * CHUNK);
        copy_commit();
    };
    auto start_queries = [&](int chunk) {
        if (chunk < a.chunks) fetch(q, a.q + table, a, head, chunk * CHUNK);
        copy_commit();
    };
    // Warp 0 reads the gates, one token per lane. Past the end: no decay, beta 0.
    float next_gate = 0.0f, next_beta = 0.0f;
    auto read_gates = [&](int chunk) {
        const int token = chunk * CHUNK + lane;
        const bool real = warp == 0 && token < a.tokens;
        const size_t from = start + (size_t)(real ? token : 0) * a.heads + head;
        next_gate = real ? a.gate[from] : 0.0f;
        next_beta = real ? from_bf16(((const uint16_t*)a.beta)[from]) : 0.0f;
    };

    // S^T in 32 bits: 16 columns of S by all 128 of its rows.
    float state[KEYS8][4];
    const size_t state_at = (size_t)chain * D * D;
    for (int n = 0; n < KEYS8; n++)
        for (int r = 0; r < 4; r++) {
            const int row = n * 8 + j * 2 + (r & 1);
            state[n][r] = a.state_in ? a.state_in[state_at + row * D + column + (r >> 1) * 8] : 0.0f;
        }
    start_keys(0);
    start_queries(0);
    read_gates(0);

    for (int chunk = 0; chunk < a.chunks; chunk++) {
        const uint32_t k = shared_address(keys[chunk & 1]);
        float *log_decay = log_decays[chunk & 1], *beta = betas[chunk & 1];
        // Where register r of result n belongs in V and out.
        auto token_of = [&](int n, int r) { return chunk * CHUNK + n * 8 + j * 2 + (r & 1); };
        auto offset_of = [&](int n, int r) {
            return table + (((size_t)token_of(n, r) * a.heads + head) * D + column + (r >> 1) * 8) * 2;
        };
        float v[TOKENS8][4];
        for (int n = 0; n < TOKENS8; n++)
            for (int r = 0; r < 4; r++)
                v[n][r] = token_of(n, r) < a.tokens
                              ? from_bf16(*(const uint16_t*)(a.v + offset_of(n, r))) : 0.0f;
        if (warp == 0) {  // running sum of the logs: the decay since the start of the chunk
            float sum = next_gate;
            for (int step = 1; step < 32; step <<= 1) {
                const float other = __shfl_up_sync(~0u, sum, step);
                if (lane >= step) sum += other;
            }
            log_decay[lane] = sum, beta[lane] = next_beta;
        }
        read_gates(chunk + 1);
        copy_wait<0>();
        __syncthreads();  // this chunk has arrived, and nobody needs the last one's K
        start_keys(chunk + 1);

        link_tokens(links, lookup, k, q, lower, log_decay, beta);

        // K S0 and Q S0, both on their side, sharing the rounded copy of S.
        float wrong[TOKENS8][4] = {}, result[TOKENS8][4] = {};
        for (int i = 0; i < D / 16; i++) {
            uint32_t s[4];
            as_left(s, state[2 * i], state[2 * i + 1]);
            add_step(wrong, s, k, ROW, i, 0, TOKENS8);
            add_step(result, s, q, ROW, i, 0, TOKENS8);
        }
        __syncthreads();  // links and lookup are ready, and everyone is done with Q
        start_queries(chunk + 1);

        for (int n = 0; n < TOKENS8; n++)
            for (int r = 0; r < 4; r++) {
                const float d = expf(log_decay[n * 8 + j * 2 + (r & 1)]);
                wrong[n][r] = v[n][r] - d * wrong[n][r];  // R = V - d K S0
                result[n][r] *= d;
            }
        // Solve for X half by half, and add G X to the output on the way.
        float x[TOKENS8][4] = {};
        uint32_t left[4], corrections[2][4];
        as_left(left, wrong[0], wrong[1]);
        add_step(x, left, links, SMALL, 0, 0, 2);
        as_left(left, x[0], x[1]);
        add_step(wrong, left, links, SMALL, 0, 2, 4);  // what the first half does to the second
        add_step(result, left, lookup, SMALL, 0, 0, 4);
        as_left(left, wrong[2], wrong[3]);
        add_step(x, left, links, SMALL, 1, 2, 4);
        as_left(left, x[2], x[3]);
        add_step(result, left, lookup, SMALL, 1, 2, 4);

        for (int n = 0; n < TOKENS8; n++)
            for (int r = 0; r < 4; r += 2) {
                const uint32_t two = BF16::pack(result[n][r] * a.scale, result[n][r + 1] * a.scale);
                if (token_of(n, r) < a.tokens) *(uint16_t*)(a.out + offset_of(n, r)) = two;
                if (token_of(n, r + 1) < a.tokens)
                    *(uint16_t*)(a.out + offset_of(n, r + 1)) = two >> 16;
            }

        // S^T = d S0^T + X^T K, with X aged to the end of the chunk.
        const float log_end = log_decay[CHUNK - 1], d = expf(log_end);
        for (int n = 0; n < TOKENS8; n++)
            for (int r = 0; r < 4; r++)
                x[n][r] *= expf(log_end - log_decay[n * 8 + j * 2 + (r & 1)]);
        for (int i = 0; i < 2; i++) as_left(corrections[i], x[2 * i], x[2 * i + 1]);
        for (int n = 0; n < KEYS8; n++)
            for (int r = 0; r < 4; r++) state[n][r] *= d;
        for (int i = 0; i < CHUNK / 16; i++)
            for (int n = 0; n < KEYS8; n += 2) {
                uint32_t b[4];
                ldmatrix_transposed(b, at(k, i * 16 + ((lane >> 3) & 1) * 8 + (lane & 7),
                                          n + (lane >> 4), ROW));
                BF16::mma(state[n], corrections[i], b[0], b[1]);
                BF16::mma(state[n + 1], corrections[i], b[2], b[3]);
            }
    }
    for (int n = 0; n < KEYS8; n++)
        for (int r = 0; r < 4; r++) {
            const int row = n * 8 + j * 2 + (r & 1);
            a.state_out[state_at + row * D + column + (r >> 1) * 8] = state[n][r];
        }
}

// Nothing is stored between steps, so no workspace is needed.
extern "C" size_t workspace_bytes(int, int, int) { return 0; }

extern "C" int gated_deltanet(const void* q, const void* k, const void* v, const float* gate,
                              const void* beta, const float* state_in, void* out, float* state_out,
                              void* /*workspace*/, int batch, int tokens, int heads, float scale,
                              cudaStream_t stream_) {
    const int chunks = (tokens + CHUNK - 1) / CHUNK;
    Args a{(const char*)q, (const char*)k, (const char*)v, (const char*)beta, gate, state_in,
           (char*)out, state_out, tokens, heads, chunks, scale};
    stream<<<dim3(D / SLICE, batch * heads), THREADS, 0, stream_>>>(a);
    return cudaGetLastError();
}
