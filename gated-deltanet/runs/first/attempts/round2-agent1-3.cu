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
// Step 2, `stream`: carry S through the chunks in order. The columns of S never meet, so each warp
//                   owns 16 of them and never needs another warp's numbers.
//
// Step 2 works on everything on its side: S^T, R^T and X^T, with 16 columns of S as the 16 rows of
// the matrix units. Each result then already sits where the next multiply wants its left input:
//   S^T K^T -> R^T,   R^T Fix^T -> X^T,   X^T K -> S^T
// so S, R and X never leave the registers. Shared memory holds K, Q, Fix, Mix and d, and a small
// desk per warp where V arrives early and `out` is put in order, so that GPU memory is read and
// written in full 32-byte pieces. Everything a chunk needs is asked into the L2 cache one chunk before
// it is copied to shared memory, so those copies are short even though shared memory is full.
#include "tensor_core.h"

static constexpr int CHUNK = 32, D = 128, SLICE = 64, WARPS = SLICE / 16, THREADS = WARPS * 32;
static constexpr int PREPARED = 2 * CHUNK * CHUNK * 2 + CHUNK * 4;  // bytes per chunk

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

// Ask for the 32 bytes at `from` to be brought into the L2 cache. Only a hint: nothing waits for it.
__device__ __forceinline__ void prefetch_l2(const void* from) {
    asm volatile("prefetch.global.L2 [%0];" ::"l"(from));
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
    static constexpr int ROW = D * 2, SMALL = CHUNK * 2, TOKENS8 = CHUNK / 8, KEYS8 = D / 8;
    // Fix and Mix are zero above the diagonal, so their top right 16 x 16 quarter is left out. The
    // rest is kept as 48 rows of 16: the left half's 32 rows, then the lower 16 of the right half.
    static constexpr int HALF = SMALL / 2, SQUARE = 48 * HALF;
    static constexpr int DESK = CHUNK * 32;  // 16 columns of V or out, for each token
    // K, Fix and d come in two sets, so the next chunk loads while this one is worked on. Q and
    // Mix are finished with earlier, so one set is enough.
    static constexpr int SET = CHUNK * (ROW + 4) + SQUARE, LOOKUP = CHUNK * ROW + SQUARE;
    __shared__ __align__(16) char memory[2 * SET + LOOKUP + WARPS * DESK];
    const uint32_t base = shared_address(memory), q = base + 2 * SET, mix = q + CHUNK * ROW;
    const int t = threadIdx.x, lane = t & 31, g = lane >> 2, j = lane & 3, warp = t >> 5;
    const int chain = blockIdx.y, head = chain % a.heads;
    const size_t batch = chain / a.heads, table = batch * a.tokens * a.heads * D * 2;
    char* desk = memory + 2 * SET + LOOKUP + warp * DESK;
    // Byte offset on the desk of columns 8 * half to 8 * half + 7. The XOR avoids bank conflicts.
    auto on_desk = [](int token, int half) { return token * 32 + ((half ^ (token >> 2 & 1)) << 4); };
    // This thread's values: column + 8 * (r >> 1) of S, V and out, for register r of a result.
    const int column = blockIdx.x * SLICE + warp * 16 + g;

    auto prepared = [&](int chunk) {
        return a.prepared + ((size_t)chain * a.chunks + chunk) * PREPARED;
    };
    auto fetch_square = [&](uint32_t to, int chunk, int which) {
        const char* from = prepared(chunk) + which * CHUNK * SMALL;
        if (t < SQUARE / 16) {
            const int row = t / 2, right = row >= CHUNK;
            copy_async(at(to, row, t % 2, HALF),
                       from + (row - right * 16) * SMALL + right * HALF + (t % 2) * 16, 16);
        }
    };
    auto start_update = [&](int chunk) {
        if (chunk < a.chunks) {
            const uint32_t k = base + (chunk & 1) * SET;
            fetch<THREADS>(k, a.k + table, a, head, chunk * CHUNK, 0, D / 8);
            fetch_square(k + CHUNK * ROW, chunk, 0);
            if (t < CHUNK / 4)
                copy_async(k + CHUNK * ROW + SQUARE + t * 16,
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

    // Lane l moves half a row at a time: row l / 2, then row 16 + l / 2.
    const int half = lane & 1;
    auto row_of = [&](int token) {  // where this lane's half of a token's row is in V and out
        return table + (((size_t)token * a.heads + head) * D + blockIdx.x * SLICE + warp * 16) * 2 +
               half * 16;
    };
    auto start_v = [&](int chunk) {
        if (chunk < a.chunks)
            for (int row = lane / 2; row < CHUNK; row += 16) {
                const int token = chunk * CHUNK + row;
                const bool real = token < a.tokens;
                copy_async(shared_address(desk) + on_desk(row, half),
                           a.v + row_of(real ? token : 0), real ? 16 : 0);
            }
        copy_commit();
    };

    // Bring a chunk's inputs into the L2. Both slices of a head need K, Q, Fix, Mix and d, so each
    // asks for every other 32 bytes of those, and for its own part of V.
    auto warm_up = [&](int chunk) {
        if (chunk >= a.chunks) return;
        static constexpr int PIECES = ROW / 32;
        for (int i = t * 2 + blockIdx.x; i < CHUNK * PIECES; i += THREADS * 2) {
            const int token = chunk * CHUNK + i / PIECES;
            if (token < a.tokens) {
                const size_t from = table + ((size_t)token * a.heads + head) * ROW + i % PIECES * 32;
                prefetch_l2(a.k + from);
                prefetch_l2(a.q + from);
            }
        }
        for (int i = t * 2 + blockIdx.x; i < PREPARED / 32; i += THREADS * 2)
            prefetch_l2(prepared(chunk) + i * 32);
        const int token = chunk * CHUNK + lane;
        if (token < a.tokens) prefetch_l2(a.v + row_of(token) - half * 16);
    };

    // S^T in 32 bits: 16 columns of S by all 128 of its rows.
    float state[KEYS8][4];
    const size_t state_at = (size_t)chain * D * D;
    for (int n = 0; n < KEYS8; n++)
        for (int r = 0; r < 4; r++) {
            const int row = n * 8 + j * 2 + (r & 1);
            state[n][r] = a.state_in ? a.state_in[state_at + row * D + column + (r >> 1) * 8] : 0.0f;
        }
    start_update(0);
    start_lookup(0);
    start_v(0);
    warm_up(1);

    for (int chunk = 0; chunk < a.chunks; chunk++) {
        const uint32_t k = base + (chunk & 1) * SET, fix = k + CHUNK * ROW;
        const float* decay = (const float*)(memory + (chunk & 1) * SET + CHUNK * ROW + SQUARE);
        // Where register r of result n belongs on the desk.
        auto cell = [&](int n, int r) {
            return (uint16_t*)(desk + on_desk(n * 8 + j * 2 + (r & 1), r >> 1) + g * 2);
        };
        copy_wait<0>();
        __syncthreads();  // this chunk has arrived, and nobody needs the last one's K and Fix
        start_update(chunk + 1);
        warm_up(chunk + 2);

        // K S0 and Q S0, both on their side, sharing the rounded copy of S.
        float wrong[TOKENS8][4] = {}, y[TOKENS8][4] = {};
        for (int i = 0; i < D / 16; i++) {
            uint32_t s[4];
            as_left(s, state[2 * i], state[2 * i + 1]);
            add_step(wrong, s, k, ROW, i);
            add_step(y, s, q, ROW, i);
        }
        // R = V - d K S0
        for (int n = 0; n < TOKENS8; n++)
            for (int r = 0; r < 4; r++) {
                const float d = decay[n * 8 + j * 2 + (r & 1)];
                wrong[n][r] = from_bf16(*cell(n, r)) - d * wrong[n][r];
                y[n][r] *= d;
            }
        // X = Fix R and out = d Q S0 + Mix R. Fix and Mix are zero above the diagonal, so the
        // second half of R can't touch the first half of the tokens.
        float x[TOKENS8][4] = {};
        for (int i = 0; i < CHUNK / 16; i++) {
            uint32_t left[4];
            as_left(left, wrong[2 * i], wrong[2 * i + 1]);
            add_step(x, left, fix + i * 16 * HALF, HALF, 0, 2 * i);
            add_step(y, left, mix + i * 16 * HALF, HALF, 0, 2 * i);
        }
        __syncthreads();  // everyone is done with Q and Mix
        start_lookup(chunk + 1);
        // Put out in order on the desk, where V is no longer needed, then write it in full pieces.
        for (int n = 0; n < TOKENS8; n++)
            for (int r = 0; r < 4; r += 2) {
                const uint32_t two = BF16::pack(y[n][r] * a.scale, y[n][r + 1] * a.scale);
                *cell(n, r) = two, *cell(n, r + 1) = two >> 16;
            }
        __syncwarp();
        for (int row = lane / 2; row < CHUNK; row += 16)
            if (chunk * CHUNK + row < a.tokens)
                *(uint4*)(a.out + row_of(chunk * CHUNK + row)) = *(const uint4*)(desk + on_desk(row, half));
        __syncwarp();  // the desk is free for the next V
        start_v(chunk + 1);

        // S^T = d S0^T + X^T K
        const float d = decay[CHUNK - 1];
        for (int n = 0; n < KEYS8; n++)
            for (int r = 0; r < 4; r++) state[n][r] *= d;
        for (int i = 0; i < CHUNK / 16; i++) {
            uint32_t left[4], b[4];
            as_left(left, x[2 * i], x[2 * i + 1]);
            for (int n = 0; n < KEYS8; n += 2) {
                ldmatrix_transposed(b, at(k, i * 16 + ((lane >> 3) & 1) * 8 + (lane & 7),
                                          n + (lane >> 4), ROW));
                BF16::mma(state[n], left, b[0], b[1]);
                BF16::mma(state[n + 1], left, b[2], b[3]);
            }
        }
    }
    for (int n = 0; n < KEYS8; n++)
        for (int r = 0; r < 4; r++) {
            const int row = n * 8 + j * 2 + (r & 1);
            a.state_out[state_at + row * D + column + (r >> 1) * 8] = state[n][r];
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
