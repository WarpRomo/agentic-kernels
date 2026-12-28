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
// One block handles one head in a single pass, with two kinds of warps side by side:
//   2 `prepare` warps make Fix, Mix and d of chunk c + 1,
//   8 `stream` warps meanwhile carry S through chunk c. The columns of S never meet, so each warp
//     owns 16 of them and never needs another warp's numbers.
// They meet at one barrier per chunk. K and Q are read from GPU memory once, Fix and Mix never go
// there, and loading and inverting happen behind the back of the part that must go in order.
//
// `prepare` inverts I + L as 2 x 2 blocks of 16 x 16, in 32 bits: half the math of going row by row.
//
// `stream` works on everything on its side: S^T, R^T and X^T, with 16 columns of S as the 16 rows of
// the matrix units. Each result then already sits where the next multiply wants its left input:
//   S^T K^T -> R^T,   R^T Fix^T -> X^T,   X^T K -> S^T
// so S, R and X never leave the registers. Shared memory only holds K, Q, Fix, Mix and d.
#include "tensor_core.h"

static constexpr int CHUNK = 32, D = 128, ROW = D * 2, SMALL = CHUNK * 2;
static constexpr int STREAMERS = D / 16 * 32, PREPARERS = CHUNK * 2, THREADS = STREAMERS + PREPARERS;

struct Args {
    const char *q, *k, *v, *beta;  // BF16 [batch, tokens, heads, D], beta without D
    const float* gate;             // log(decay) [batch, tokens, heads]
    const float* state_in;         // [batch, heads, D, D] or null for zeros
    char* out;                     // like v
    float* state_out;              // like state_in
    int tokens, heads, chunks;
    float scale;
};

// Two sets of everything `stream` reads: one in use, one being prepared. 45.5 KB in total, so two
// blocks fit on an SM.
struct Memory {
    struct Set { char k[CHUNK * ROW], q[CHUNK * ROW], fix[CHUNK * SMALL], mix[CHUNK * SMALL]; } set[2];
    float solve[CHUNK][CHUNK];         // I + L, replaced by its inverse
    float d[2][CHUNK];                 // decay from the start of the chunk
    float log_d[CHUNK], beta[CHUNK];   // only for `prepare`; log_d is a log2
};

// Everyone meets: the new chunk is prepared and the old one's set is free.
__device__ __forceinline__ void meet_all() {
    asm volatile("bar.sync 0, %0;" ::"n"(THREADS) : "memory");
}
// Only the `prepare` warps meet.
__device__ __forceinline__ void meet_preparers() {
    asm volatile("bar.sync 1, %0;" ::"n"(PREPARERS) : "memory");
}

__device__ __forceinline__ float from_bf16(uint16_t x) { return __uint_as_float((uint32_t)x << 16); }

// Address of 16-byte piece `piece` of row `row`. The XOR spreads rows over memory banks.
__device__ __forceinline__ uint32_t at(uint32_t base, int row, int piece, int row_bytes) {
    return base + row * row_bytes + ((piece ^ (row & (row_bytes / 16 - 1) & 7)) << 4);
}

// Fetch the CHUNK rows from `first` on of a [tokens, heads, D] table. Rows past the end are zeros.
__device__ __forceinline__ void fetch(uint32_t to, const char* table, const Args& a, int head,
                                      int first, int t) {
    static constexpr int PIECES = ROW / 16;
    for (int i = t; i < CHUNK * PIECES; i += PREPARERS) {
        const int row = i / PIECES, piece = i % PIECES;
        const bool real = first + row < a.tokens;
        const size_t from = ((size_t)(real ? first + row : 0) * a.heads + head) * ROW;
        copy_async(at(to, row, piece, ROW), table + from + piece * 16, real ? 16 : 0);
    }
}

// Running decay inside the chunk, log2 of d(t, start), and beta. Past the end: no decay, beta 0.
// One warp does it, a token per thread.
__device__ __forceinline__ void load_gates(Memory& m, const Args& a, size_t batch, int head,
                                           int first, int t) {
    const bool real = first + t < a.tokens;
    const size_t from = (batch * a.tokens + first + t) * a.heads + head;
    float sum = real ? a.gate[from] * 1.44269504f : 0.0f;  // log2, for exp2_fast
    m.beta[t] = real ? from_bf16(((const uint16_t*)a.beta)[from]) : 0.0f;
    for (int step = 1; step < CHUNK; step <<= 1) {
        const float other = __shfl_up_sync(~0u, sum, step);
        if (t >= step) sum += other;
    }
    m.log_d[t] = sum;
}

// c += A B for one 16-row group: A's rows start at `row_a`, B is [16 * steps, 8 * columns].
// Only the lower triangle of the result is ever used, so blocks fully above it are skipped.
template <int COLUMNS, int STEPS, bool TRANSPOSED_B>
__device__ __forceinline__ void multiply(float (&c)[COLUMNS][4], uint32_t a_base, int row_a,
                                         int a_bytes, uint32_t b_base, int b_bytes) {
    const int lane = threadIdx.x & 31;
    for (int i = 0; i < STEPS; i++) {
        uint32_t a[4], b[4];
        ldmatrix(a, at(a_base, row_a + (lane & 7) + ((lane >> 3) & 1) * 8, i * 2 + (lane >> 4),
                       a_bytes));
        for (int n = 0; n < COLUMNS; n += 2) {
            if (n * 8 >= row_a + 16) continue;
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

// A 16 x 16 left input made from two neighbouring 16 x 8 results, without leaving the registers.
__device__ __forceinline__ void as_left(uint32_t (&a)[4], const float (&c0)[4],
                                        const float (&c1)[4]) {
    a[0] = BF16::pack(c0[0], c0[1]), a[1] = BF16::pack(c0[2], c0[3]);
    a[2] = BF16::pack(c1[0], c1[1]), a[3] = BF16::pack(c1[2], c1[3]);
}

// c += A B^T for one 16-column step of A. B is [CHUNK, 16 * steps]: a row per token.
__device__ __forceinline__ void add_step(float (&c)[CHUNK / 8][4], const uint32_t (&a)[4],
                                         uint32_t b_base, int b_bytes, int step, int first = 0) {
    const int lane = threadIdx.x & 31;
    for (int n = first; n < CHUNK / 8; n += 2) {
        uint32_t b[4];
        ldmatrix(b, at(b_base, n * 8 + (lane >> 4) * 8 + (lane & 7), step * 2 + ((lane >> 3) & 1),
                       b_bytes));
        BF16::mma(c[n], a, b[0], b[1]);
        BF16::mma(c[n + 1], a, b[2], b[3]);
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

// Make Fix, Mix and d of one chunk. t counts from 0 over the `prepare` threads.
__device__ __forceinline__ void prepare(Memory& m, const Args& a, size_t batch, int head, int chunk,
                                        int t) {
    static constexpr int HALF = CHUNK / 2;
    auto& set = m.set[chunk & 1];
    auto& solve = m.solve;
    const uint32_t k = shared_address(set.k), q = shared_address(set.q),
                   fix = shared_address(set.fix), mix = shared_address(set.mix);
    const int g = (t & 31) >> 2, j = t & 3, first_row = t / 32 * 16;
    const size_t table = batch * a.tokens * a.heads * ROW;
    // Where register r of 16 x 8 result n sits in a CHUNK x CHUNK matrix.
    auto row_of = [&](int r) { return first_row + g + (r >> 1) * 8; };
    auto column_of = [&](int n, int r) { return n * 8 + j * 2 + (r & 1); };

    fetch(k, a.k + table, a, head, chunk * CHUNK, t);
    fetch(q, a.q + table, a, head, chunk * CHUNK, t);
    copy_commit();
    if (t < CHUNK) load_gates(m, a, batch, head, chunk * CHUNK, t);
    copy_wait<0>();
    meet_preparers();

    // k_t . k_s and q_t . k_s for all pairs in the chunk. They become I + L and G.
    float kk[CHUNK / 8][4] = {}, qk[CHUNK / 8][4] = {};
    multiply<CHUNK / 8, D / 16, true>(kk, k, first_row, ROW, k, ROW);
    multiply<CHUNK / 8, D / 16, true>(qk, q, first_row, ROW, k, ROW);
    for (int n = 0; n < CHUNK / 8; n++)
        for (int r = 0; r < 4; r++) {
            const int row = row_of(r), column = column_of(n, r);
            const float d = column <= row ? exp2_fast(m.log_d[row] - m.log_d[column]) : 0.0f;
            solve[row][column] = column < row ? m.beta[row] * d * kk[n][r] : 0.0f;
            qk[n][r] *= d;
        }
    put<CHUNK / 8>(mix, first_row, SMALL, qk);
    meet_preparers();

    // Invert I + L = [A 0; C B] by halves: [A^-1 0; -B^-1 C A^-1  B^-1].
    // A^-1 and B^-1 together: thread t solves for column t of the whole inverse.
    const int block = t / HALF * HALF;
    float y[HALF];
    if (t < CHUNK) {
        for (int row = 0; row < HALF; row++) y[row] = block + row == t ? 1.0f : 0.0f;
        // Each solved row is taken out of all the rows below at once, so no long chain of waits.
#pragma unroll
        for (int s = 0; s < HALF; s++)
#pragma unroll
            for (int row = s + 1; row < HALF; row++)
                y[row] -= solve[block + row][block + s] * y[s];
    }
    meet_preparers();  // A and B have been read, so their inverses can take their place
    if (t < CHUNK) {
#pragma unroll
        for (int row = 0; row < HALF; row++) solve[block + row][t] = y[row];
    }
    meet_preparers();
    // to = sign * left * right, all 16 x 16. A thread makes 4 neighbours of one row.
    auto multiply_half = [&](float* to, const float* left, const float* right, float sign) {
        const int row = t >> 2, column = (t & 3) * 4;
        float4 sum = {};
#pragma unroll
        for (int s = 0; s < HALF; s++) {
            const float l = left[row * CHUNK + s];
            const float4 r = *(const float4*)(right + s * CHUNK + column);
            sum.x += l * r.x, sum.y += l * r.y, sum.z += l * r.z, sum.w += l * r.w;
        }
        *(float4*)(to + row * CHUNK + column) =
            make_float4(sign * sum.x, sign * sum.y, sign * sum.z, sign * sum.w);
        meet_preparers();
    };
    // C A^-1 goes in the unused corner above the diagonal, the final product where C was.
    multiply_half(&solve[0][HALF], &solve[HALF][0], &solve[0][0], 1.0f);
    multiply_half(&solve[HALF][0], &solve[HALF][HALF], &solve[0][HALF], -1.0f);

    float c[CHUNK / 8][4], mixed[CHUNK / 8][4] = {};
    for (int n = 0; n < CHUNK / 8; n++)
        for (int r = 0; r < 4; r++) {
            const int row = row_of(r), column = column_of(n, r);
            c[n][r] = column <= row ? solve[row][column] * m.beta[column] : 0.0f;
        }
    put<CHUNK / 8>(fix, first_row, SMALL, c);  // not aged yet, which is what Mix needs
    meet_preparers();
    multiply<CHUNK / 8, CHUNK / 16, false>(mixed, mix, first_row, SMALL, fix, SMALL);
    meet_preparers();  // the inputs of Mix have been read and can be replaced by the results
    for (int n = 0; n < CHUNK / 8; n++)
        for (int r = 0; r < 4; r++) c[n][r] *= exp2_fast(m.log_d[CHUNK - 1] - m.log_d[row_of(r)]);
    put<CHUNK / 8>(fix, first_row, SMALL, c);
    put<CHUNK / 8>(mix, first_row, SMALL, mixed);
    if (t < CHUNK) m.d[chunk & 1][t] = exp2_fast(m.log_d[t]);
}

// Carry 16 columns of S through all chunks.
__device__ __forceinline__ void stream(Memory& m, const Args& a, int chain, size_t batch, int head) {
    static constexpr int TOKENS8 = CHUNK / 8, KEYS8 = D / 8;
    const int t = threadIdx.x, lane = t & 31, g = lane >> 2, j = lane & 3;
    const size_t table = batch * a.tokens * a.heads * ROW;
    // This thread's values: column + 8 * (r >> 1) of S, V and out, for register r of a result.
    const int column = t / 32 * 16 + g;
    // Where register r of result n belongs in V and out.
    auto token_of = [&](int chunk, int n, int r) { return chunk * CHUNK + n * 8 + j * 2 + (r & 1); };
    auto offset_of = [&](int chunk, int n, int r) {
        return table +
               (((size_t)token_of(chunk, n, r) * a.heads + head) * D + column + (r >> 1) * 8) * 2;
    };
    auto start_v = [&](uint32_t (&v)[TOKENS8][4], int chunk) {
        for (int n = 0; n < TOKENS8; n++)
            for (int r = 0; r < 4; r++)
                v[n][r] = token_of(chunk, n, r) < a.tokens
                              ? *(const uint16_t*)(a.v + offset_of(chunk, n, r)) : 0;
    };

    // S^T in 32 bits: 16 columns of S by all 128 of its rows.
    float state[KEYS8][4];
    const size_t state_at = (size_t)chain * D * D;
    for (int n = 0; n < KEYS8; n++)
        for (int r = 0; r < 4; r++) {
            const int row = n * 8 + j * 2 + (r & 1);
            state[n][r] = a.state_in ? a.state_in[state_at + row * D + column + (r >> 1) * 8] : 0.0f;
        }
    uint32_t v[TOKENS8][4];
    start_v(v, 0);

    for (int chunk = 0; chunk < a.chunks; chunk++) {
        // Two tokens of V per register, to leave room for the results below.
        uint32_t v2[TOKENS8][2];
        for (int n = 0; n < TOKENS8; n++)
            for (int h = 0; h < 2; h++) v2[n][h] = v[n][2 * h] | v[n][2 * h + 1] << 16;
        meet_all();
        const auto& set = m.set[chunk & 1];
        const float* decay = m.d[chunk & 1];
        const uint32_t k = shared_address(set.k), q = shared_address(set.q),
                       fix = shared_address(set.fix), mix = shared_address(set.mix);

        // R = V - d K S0, then rounded, ready to be a left input.
        uint32_t wrong[CHUNK / 16][4];
        {
            float r0[TOKENS8][4] = {};
            for (int i = 0; i < D / 16; i++) {
                uint32_t s[4];
                as_left(s, state[2 * i], state[2 * i + 1]);
                add_step(r0, s, k, ROW, i);
            }
            for (int n = 0; n < TOKENS8; n++)
                for (int r = 0; r < 4; r++) {
                    const uint32_t two = v2[n][r >> 1];
                    r0[n][r] = __uint_as_float(r & 1 ? two & 0xffff0000u : two << 16) -
                               decay[n * 8 + j * 2 + (r & 1)] * r0[n][r];
                }
            for (int i = 0; i < CHUNK / 16; i++) as_left(wrong[i], r0[2 * i], r0[2 * i + 1]);
        }
        // out = scale * (d Q S0 + Mix R). Fix and Mix are zero above the diagonal, so the second
        // half of R can't touch the first half of the tokens.
        {
            float y[TOKENS8][4] = {};
            for (int i = 0; i < D / 16; i++) {
                uint32_t s[4];
                as_left(s, state[2 * i], state[2 * i + 1]);
                add_step(y, s, q, ROW, i);
            }
            for (int n = 0; n < TOKENS8; n++)
                for (int r = 0; r < 4; r++) y[n][r] *= decay[n * 8 + j * 2 + (r & 1)];
            for (int i = 0; i < CHUNK / 16; i++) add_step(y, wrong[i], mix, SMALL, i, 2 * i);
            for (int n = 0; n < TOKENS8; n++)
                for (int r = 0; r < 4; r += 2) {
                    const uint32_t two = BF16::pack(y[n][r] * a.scale, y[n][r + 1] * a.scale);
                    if (token_of(chunk, n, r) < a.tokens)
                        *(uint16_t*)(a.out + offset_of(chunk, n, r)) = two;
                    if (token_of(chunk, n, r + 1) < a.tokens)
                        *(uint16_t*)(a.out + offset_of(chunk, n, r + 1)) = two >> 16;
                }
        }
        // X = Fix R
        uint32_t left[CHUNK / 16][4];
        {
            float x[TOKENS8][4] = {};
            for (int i = 0; i < CHUNK / 16; i++) add_step(x, wrong[i], fix, SMALL, i, 2 * i);
            for (int i = 0; i < CHUNK / 16; i++) as_left(left[i], x[2 * i], x[2 * i + 1]);
        }
        start_v(v, chunk + 1);  // arrives during the update

        // S^T = d S0^T + X^T K
        const float d = decay[CHUNK - 1];
        for (int n = 0; n < KEYS8; n++)
            for (int r = 0; r < 4; r++) state[n][r] *= d;
        for (int i = 0; i < CHUNK / 16; i++)
            for (int n = 0; n < KEYS8; n += 2) {
                uint32_t b[4];
                ldmatrix_transposed(b, at(k, i * 16 + ((lane >> 3) & 1) * 8 + (lane & 7),
                                          n + (lane >> 4), ROW));
                BF16::mma(state[n], left[i], b[0], b[1]);
                BF16::mma(state[n + 1], left[i], b[2], b[3]);
            }
    }
    for (int n = 0; n < KEYS8; n++)
        for (int r = 0; r < 4; r++) {
            const int row = n * 8 + j * 2 + (r & 1);
            a.state_out[state_at + row * D + column + (r >> 1) * 8] = state[n][r];
        }
}

__global__ void __launch_bounds__(THREADS, 2) one_head(Args a) {
    __shared__ __align__(16) Memory memory;
    const int chain = blockIdx.x, head = chain % a.heads;
    const size_t batch = chain / a.heads;
    if (threadIdx.x < STREAMERS) {
        stream(memory, a, chain, batch, head);  // meets once per chunk, before using it
    } else {
        for (int chunk = 0; chunk < a.chunks; chunk++) {
            prepare(memory, a, batch, head, chunk, threadIdx.x - STREAMERS);
            meet_all();  // once per chunk, after making it
        }
    }
}

// Nothing is stored between steps any more, so `prepared` can be tiny.
extern "C" size_t workspace_bytes(int, int, int) { return 16; }

extern "C" int gated_deltanet(const void* q, const void* k, const void* v, const float* gate,
                              const void* beta, const float* state_in, void* out, float* state_out,
                              void* /*prepared*/, int batch, int tokens, int heads, float scale,
                              cudaStream_t stream_) {
    const int chunks = (tokens + CHUNK - 1) / CHUNK;
    Args a{(const char*)q, (const char*)k, (const char*)v, (const char*)beta, gate, state_in,
           (char*)out, state_out, tokens, heads, chunks, scale};
    one_head<<<batch * heads, THREADS, 0, stream_>>>(a);
    return cudaGetLastError();
}
