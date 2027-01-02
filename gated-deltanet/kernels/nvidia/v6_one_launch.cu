// Written by the agent loop: run `questions`, try 3 (see runs/questions). It grew out of
// v5_agent_loop.cu, which the loop's agents wrote too. One part was changed by hand afterwards: how
// blocks share the work without relying on their order, see `gated_deltanet_blocks`.
//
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
// Step 1, `prepare`: Fix, Mix and d of a chunk. I + L is inverted as 2 x 2 blocks of 16 x 16, in 32
//                   bits: half the math of going row by row.
// Step 2, `stream`: carry S through the chunks in order. The columns of S never meet, so each warp
//                   owns 16 of them and never needs another warp's numbers.
//
// Both steps run at the same time, as different blocks of one kernel. Step 1 mostly waits for GPU
// memory and step 2 mostly for the matrix units, so together they keep both busy. Step 1 works on the
// chunks in the order in which step 2 needs them, just ahead of it, so step 2 finds K, Q and the
// results of step 1 in the L2 cache. See `gated_deltanet_blocks`.
//
// Step 2 works on everything on its side: S^T, R^T and X^T, with 16 columns of S as the 16 rows of
// the matrix units. Each result then already sits where the next multiply wants its left input:
//   S^T K^T -> R^T,   R^T Fix^T -> X^T,   X^T K -> S^T
// so S, R and X never leave the registers. Shared memory only holds K, Q, V, Fix, Mix and d.
//
// The three big products (K S0, Q S0, K^T X) use FP16 inputs and 16-bit sums, which the matrix units
// of GeForce chips do twice as fast as 32-bit sums. FP16 is finer than BF16 but has a small range, so
// everything is first scaled by powers of two, which is exact: each key and query to a length of 1 to
// 2 (step 1 finds the scales), and each column of S and X to a largest value of 1 to 2. Sums then stay
// below 128, whatever the input.
//
// For calling it from a model (MODEL, gated_deltanet_in_a_model):
//   Keys and queries of any length, used as if their length was 1. They aren't touched. What
//   multiplies them takes the factor instead: L, G, d and Fix. Lengths above 1e19 are too large.
//   Fewer heads of K and Q than of V. Then `heads / key_heads` neighbours use the same ones.
#include "tensor_core.h"

static constexpr int CHUNK = 32, D = 128, SLICE = 64, WARPS = SLICE / 16, THREADS = WARPS * 32;
static constexpr int SLICES = D / SLICE;
static constexpr int PREPARED = 2 * CHUNK * CHUNK * 2 + 4 * CHUNK * 4;  // bytes per chunk
static constexpr int PREPARED_MODEL = PREPARED + 128;  // still whole cache lines
template <bool MODEL> static constexpr int PREPARED_BYTES = MODEL ? PREPARED_MODEL : PREPARED;

static constexpr int MOST_SMS = 509;  // with more, some would share a counter, which only costs speed
static constexpr int COUNTERS = 3 + MOST_SMS;

struct Args {
    const char *q, *k, *v, *beta;  // BF16 [batch, tokens, heads, D], beta without D
    const float* gate;             // log(decay) [batch, tokens, heads]
    const float* state_in;         // [batch, heads, D, D] or null for zeros
    char* out;                     // like v
    float* state_out;              // like state_in
    char* prepared;                // per chunk: Fix and Mix (BF16, CHUNK x CHUNK), then 4 rows of floats:
                                   // d / k_scale, d / q_scale, k_scale, q_scale
                                   // With MODEL the first two rows are also divided by the lengths,
                                   // and d of the last token follows
    int tokens, heads, chunks, chains;  // chains: batch * heads
    float scale;
    int key_heads, normalize;      // only read with MODEL
    int* ready;                    // per chunk: 1 once it is prepared
    int* handed_over;              // per chain and slice: 1 once its first part is in state_out
    int *taken, *started, *on_sm;  // counters: chunks taken by step 1, blocks doing step 1 and step 2,
                                   // blocks started on each SM
    int preparers, pairs;          // blocks that do step 1, and pairs of blocks that do step 2
};

__device__ __forceinline__ float from_bf16(uint16_t x) { return __uint_as_float((uint32_t)x << 16); }

// The power of two that brings `size` into [1, 2), and its inverse. Both are normal floats.
struct Scale { float to, back; };
__device__ __forceinline__ Scale power_of_two(int exponent) {
    exponent = min(max(exponent, -126), 126);
    return {__uint_as_float((uint32_t)(127 - exponent) << 23),
            __uint_as_float((uint32_t)(127 + exponent) << 23)};
}
__device__ __forceinline__ int exponent_of(float size) {  // size >= 0; 0 for a size of zero
    return size == 0.0f ? 0 : (int)(__float_as_uint(size) >> 23) - 127;
}

// Like BF16::mma, but in FP16 and with sums in FP16: c is 2 registers of 2 values.
__device__ __forceinline__ void mma_half(uint32_t* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, "
        "{%0,%1};"
        : "+r"(c[0]), "+r"(c[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// Two floats to FP16. Blackwell does both in one instruction. Before it, each is one of the slow ones.
__device__ __forceinline__ uint32_t pack_half(float x, float y) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint32_t v;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(v) : "f"(x), "f"(y));
    return v;
#else
    return FP16::pack(x, y);
#endif
}
__device__ __forceinline__ float2 unpack_half(uint32_t v) {
    return __half22float2(*reinterpret_cast<__half2*>(&v));
}

// Address of 16-byte piece `piece` of row `row`. The XOR spreads rows over memory banks.
__device__ __forceinline__ uint32_t at(uint32_t base, int row, int piece, int row_bytes) {
    return base + row * row_bytes + ((piece ^ (row & (row_bytes / 16 - 1) & 7)) << 4);
}

// Fetch rows [first, first + CHUNK) of K or Q, [batch, tokens, key_heads, D], for a head of V. Rows
// past the end are zeros.
template <int COUNT, bool MODEL>
__device__ __forceinline__ void fetch(uint32_t to, const char* table, const Args& a, size_t batch,
                                      int head, int first) {
    static constexpr int pieces = D / 8;
    const int heads = MODEL ? a.key_heads : a.heads;
    table += batch * a.tokens * heads * D * 2;
    if constexpr (MODEL) head /= a.heads / heads;
    for (int i = threadIdx.x; i < CHUNK * pieces; i += COUNT) {
        const int row = i / pieces, piece = i % pieces;
        const bool real = first + row < a.tokens;
        const size_t from = ((size_t)(real ? first + row : 0) * heads + head) * D * 2;
        copy_async(at(to, row, piece, pieces * 16), table + from + piece * 16,
                   real ? 16 : 0);
    }
}

// One token's log2 of the decay, and beta. Past the end: no decay, beta 0.
struct Gates { float decay, beta; };
__device__ __forceinline__ Gates load_gates(const Args& a, size_t batch, int head, int first) {
    const int token = first + threadIdx.x;
    if (threadIdx.x >= CHUNK || token >= a.tokens) return {0.0f, 0.0f};
    const size_t from = (batch * a.tokens + token) * a.heads + head;
    return {a.gate[from] * 1.44269504f, from_bf16(((const uint16_t*)a.beta)[from])};  // for exp2_fast
}

// Running decay inside the chunk: the sum of the logs up to each token.
__device__ __forceinline__ float sum_up_to(float value) {
    static_assert(CHUNK == 32, "one warp adds up the logs of the whole chunk");
    for (int step = 1; step < 32; step <<= 1) {
        const float other = __shfl_up_sync(~0u, value, step);
        if ((threadIdx.x & 31) >= step) value += other;
    }
    return value;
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

// The same in FP16, with each of the thread's two rows scaled.
__device__ __forceinline__ void as_left_half(uint32_t (&a)[4], const float (&c0)[4],
                                             const float (&c1)[4], const Scale (&scale)[2]) {
    for (int h = 0; h < 2; h++) {
        a[h] = pack_half(c0[2 * h] * scale[h].to, c0[2 * h + 1] * scale[h].to);
        a[2 + h] = pack_half(c1[2 * h] * scale[h].to, c1[2 * h + 1] * scale[h].to);
    }
}

// Scales for the two rows a thread holds, from the largest value in each whole row.
template <int COLUMNS>
__device__ __forceinline__ void scale_rows(Scale (&scale)[2], const float (&c)[COLUMNS][4]) {
    for (int h = 0; h < 2; h++) {
        float largest = 0.0f;
        for (int n = 0; n < COLUMNS; n++)
            largest = fmaxf(largest, fmaxf(fabsf(c[n][2 * h]), fabsf(c[n][2 * h + 1])));
        scale[h] = power_of_two(exponent_of(quad_max(largest)));
    }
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

// The same in FP16. B is a full [CHUNK, D] table.
__device__ __forceinline__ void add_step_half(uint32_t (&c)[CHUNK / 8][2], const uint32_t (&a)[4],
                                              uint32_t b_base, int step) {
    const int lane = threadIdx.x & 31;
    for (int n = 0; n < CHUNK / 8; n += 2) {
        uint32_t b[4];
        ldmatrix(b, at(b_base, n * 8 + (lane >> 4) * 8 + (lane & 7), step * 2 + ((lane >> 3) & 1),
                       D * 2));
        mma_half(c[n], a, b[0], b[1]);
        mma_half(c[n + 1], a, b[2], b[3]);
    }
}

// Turn a whole table of K or Q from BF16 into scaled FP16, in place. scales: one per row.
template <int COUNT>
__device__ __forceinline__ void convert(uint32_t table, const float* scales) {
    for (int i = threadIdx.x; i < CHUNK * (D / 8); i += COUNT) {
        const int row = i / (D / 8);
        const uint32_t address = at(table, row, i % (D / 8), D * 2);
        const float scale = scales[row];
        uint32_t x[4];
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3]) : "r"(address));
        for (int n = 0; n < 4; n++)
            x[n] = pack_half(__uint_as_float(x[n] << 16) * scale,
                              __uint_as_float(x[n] & 0xffff0000u) * scale);
        asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};"
                     :: "r"(address), "r"(x[0]), "r"(x[1]), "r"(x[2]), "r"(x[3]));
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

// c[n][r] for an n that is only known at run time. Plain c[n][r] would put the array on the stack, in GPU
// memory. When that was full, and so partly moved to the computer's, `prepare` got much slower.
template <int COLUMNS>
__device__ __forceinline__ float pick(const float (&c)[COLUMNS][4], int n, int r) {
    float value = 0.0f;
#pragma unroll
    for (int i = 0; i < COLUMNS; i++)
        if (i == n) value = c[i][r];
    return value;
}

// The inverse of a length, from its square. The small number is the one that flash-linear-attention uses.
// For a row of zeros any factor is right, and a large one would cost the other tokens precision.
__device__ __forceinline__ float inverse_length(float square) {
    return square == 0.0f ? 1.0f : rsqrtf(square + 1e-6f);
}

// All chunks of all chains (a chain is a head of one batch entry) are laid in a row and cut into equal
// parts, one per pair of `stream` blocks, so that no SM is left with more work than another. A chain
// that lies across a cut is shared. Its first chunks are done by the pair before the cut, at the very
// start, and its last chunks by the pair after the cut, at the very end, so nobody has to wait long.
// For that, a pair goes through its chains from the last one to the first. A part is never shorter
// than a chain, so a chain has at most one cut.
struct Part { long long begin, end; };
__device__ __forceinline__ Part part_of(const Args& a, int pair) {
    const long long all = (long long)a.chains * a.chunks;
    return {all * pair / a.pairs, all * (pair + 1) / a.pairs};
}

// Shared memory of a block that does step 1. K and Q have their own place, so that the next chunk's
// can arrive while this one's matrix is inverted.
struct PrepareMemory {
    char inputs[2 * CHUNK * D * 2];
    char squares[2 * CHUNK * CHUNK * 2];
    float lower[CHUNK][CHUNK], inverse[CHUNK][CHUNK];
    float decay[CHUNK], beta[CHUNK];
    int exponent[2][CHUNK];          // of the lengths of the keys and the queries, rounded down
    float inverse_length[2][CHUNK];  // 1 / these lengths, only with MODEL
    int item;                        // the chunk to do next, by number
};

// Step 1. Warps 0 and 1 make K K^T and Fix, warps 2 and 3 Q K^T and Mix, 16 rows each.
template <bool MODEL>
__device__ __forceinline__ void prepare(const Args& a, PrepareMemory& memory) {
    static constexpr int ROW = D * 2, SQUARE = CHUNK * CHUNK * 2, SMALL = CHUNK * 2;
    auto& lower = memory.lower;
    auto& inverse = memory.inverse;
    auto& decay = memory.decay;
    auto& beta = memory.beta;
    const uint32_t k = shared_address(memory.inputs), q = k + CHUNK * ROW,
                   mix = shared_address(memory.squares), fix = mix + SQUARE;
    const int t = threadIdx.x, lane = t & 31, g = lane >> 2, j = lane & 3, warp = t >> 5;
    const int group = warp & 1, of_q = warp >> 1;

    // The chunks in the order in which step 2 needs them: first the first chunk of every pair, and so
    // on. Each block takes the next one that nobody has, so that one running block is enough for all
    // chunks to get done. Thread 0 takes it, and the others can read it after a barrier.
    struct Item { int chain, chunk; };  // chain = -1 if there is none
    const int items = (int)(((long long)a.chains * a.chunks + a.pairs - 1) / a.pairs) * a.pairs;
    auto take = [&] {
        if (t != 0) return;
        int number;
        Part part;
        do {  // parts can differ by one chunk
            number = atomicAdd(a.taken, 1);
            part = part_of(a, number % a.pairs);
        } while (number < items && number / a.pairs >= part.end - part.begin);
        memory.item = number;
    };
    auto taken = [&]() -> Item {
        const int number = memory.item;
        if (number >= items) return {-1, 0};
        const Part part = part_of(a, number % a.pairs);
        long long step = number / a.pairs;
        int chain = (int)((part.end - 1) / a.chunks);
        const long long in_first = part.end - max(part.begin, (long long)chain * a.chunks);
        if (step >= in_first) {
            step -= in_first;
            chain -= 1 + (int)(step / a.chunks);
            step %= a.chunks;
        }
        const long long chain_at = (long long)chain * a.chunks;
        return {chain, (int)(max(part.begin, chain_at) - chain_at + step)};
    };
    // Everything a chunk needs from GPU memory. It arrives in the background.
    auto start_fetch = [&](const Item& item) -> Gates {
        Gates gates = {0.0f, 0.0f};
        if (item.chain >= 0) {
            const int head = item.chain % a.heads;
            fetch<THREADS, MODEL>(k, a.k, a, item.chain / a.heads, head, item.chunk * CHUNK);
            fetch<THREADS, MODEL>(q, a.q, a, item.chain / a.heads, head, item.chunk * CHUNK);
            gates = load_gates(a, item.chain / a.heads, head, item.chunk * CHUNK);
        }
        copy_commit();
        return gates;
    };

    // Fix and Mix have to be in GPU memory before anyone is told that they are. Waiting for that takes
    // long, so it's done later, with the next chunk on its way.
    int* written = nullptr;  // the flag of the chunk that was written last
    auto tell = [&] {
        __threadfence();
        __syncthreads();
        if (t == 0 && written) *(volatile int*)written = 1;
    };

    take();
    __syncthreads();
    Item item = taken();
    Gates gates = start_fetch(item);
    while (item.chain >= 0) {
        copy_wait<0>();
        const float sum = sum_up_to(gates.decay);
        if (t < CHUNK) decay[t] = sum, beta[t] = gates.beta;
        __syncthreads();

        // k_t . k_s or q_t . k_s for all pairs in the chunk, and q_t . q_t for the length of each
        // query, of which only the 16 x 16 block on the diagonal is needed.
        float products[CHUNK / 8][4] = {}, qq[2][4] = {};
        multiply<CHUNK / 8, D / 16, true>(products, of_q ? q : k, group * 16, ROW, k, ROW);
        if (of_q) multiply<2, D / 16, true>(qq, q, group * 16, ROW, q + group * 16 * ROW, ROW);
        for (int r = 0; r < 4; r++)
            if (g == j * 2 + (r & 1)) {  // on the diagonal
                const int row = group * 16 + g + (r >> 1) * 8;
                const float square = of_q ? qq[r >> 1][r] : pick(products, group * 2 + (r >> 1), r);
                memory.exponent[of_q][row] = exponent_of(square) >> 1;  // of the root
                if constexpr (MODEL)
                    memory.inverse_length[of_q][row] = a.normalize ? inverse_length(square) : 1.0f;
            }
        take();
        tell();  // also makes sure that everyone is done with K and Q
        const Item next = taken();
        gates = start_fetch(next);

        for (int n = 0; n < CHUNK / 8; n++)
            for (int r = 0; r < 4; r++) {
                const int row = group * 16 + g + (r >> 1) * 8, column = n * 8 + j * 2 + (r & 1);
                float d = column <= row ? exp2_fast(decay[row] - decay[column]) : 0.0f;
                if constexpr (MODEL)
                    products[n][r] *= memory.inverse_length[of_q][row] * memory.inverse_length[0][column];
                products[n][r] *= d;
                if (!of_q) lower[row][column] = column < row ? beta[row] * products[n][r] : 0.0f;
            }
        if (of_q) put<CHUNK / 8>(mix, group * 16, SMALL, products);
        __syncthreads();

        // Invert I + L = [A 0; C B] by halves: [A^-1 0; -B^-1 C A^-1  B^-1].
        static constexpr int HALF = CHUNK / 2;
        // A^-1 and B^-1 together: thread t solves for column t of the whole inverse.
        if (t < CHUNK) {
            const int block = t / HALF * HALF;
            float y[HALF];
            for (int row = 0; row < HALF; row++) y[row] = block + row == t ? 1.0f : 0.0f;
            // Each solved row is taken out of all the rows below at once, so no long chain of waits.
#pragma unroll
            for (int s = 0; s < HALF; s++)
#pragma unroll
                for (int row = s + 1; row < HALF; row++)
                    y[row] -= lower[block + row][block + s] * y[s];
#pragma unroll
            for (int row = 0; row < HALF; row++) {
                inverse[block + row][t] = y[row];
                if (block) inverse[row][t] = 0.0f;
            }
        }
        __syncthreads();
        // to = sign * left * right, all 16 x 16. A thread makes 4 neighbours of one row.
        auto multiply_half = [&](float* to, const float* left, const float* right, float sign) {
            const int row = t >> 2, column = (t & 3) * 4;
            float4 sum = {};
#pragma unroll
            for (int s = 0; s < HALF && row < HALF; s++) {
                const float l = left[row * CHUNK + s];
                const float4 r = *(const float4*)(right + s * CHUNK + column);
                sum.x += l * r.x, sum.y += l * r.y, sum.z += l * r.z, sum.w += l * r.w;
            }
            if (row < HALF)
                *(float4*)(to + row * CHUNK + column) =
                    make_float4(sign * sum.x, sign * sum.y, sign * sum.z, sign * sum.w);
            __syncthreads();
        };
        // C A^-1 goes in the unused corner of `lower`.
        multiply_half(&lower[0][HALF], &lower[HALF][0], &inverse[0][0], 1.0f);
        multiply_half(&inverse[HALF][0], &inverse[HALF][HALF], &lower[0][HALF], -1.0f);
        float c[CHUNK / 8][4] = {};
        if (!of_q) {
            for (int n = 0; n < CHUNK / 8; n++)
                for (int r = 0; r < 4; r++) {
                    const int row = group * 16 + g + (r >> 1) * 8, column = n * 8 + j * 2 + (r & 1);
                    c[n][r] = inverse[row][column] * beta[column];
                }
            put<CHUNK / 8>(fix, group * 16, SMALL, c);  // not aged yet, which is what Mix needs
        }
        __syncthreads();
        if (of_q) multiply<CHUNK / 8, CHUNK / 16, false>(c, mix, group * 16, SMALL, fix, SMALL);

        const size_t at_chunk = (size_t)item.chain * a.chunks + item.chunk;
        char* to = a.prepared + at_chunk * PREPARED_BYTES<MODEL>;
        if (t < CHUNK) {
            float* numbers = (float*)(to + 2 * SQUARE);
            const float d = exp2_fast(decay[t]);
            const Scale k_scale = power_of_two(memory.exponent[0][t]),
                        q_scale = power_of_two(memory.exponent[1][t]);
            numbers[t] = d * (MODEL ? memory.inverse_length[0][t] : 1.0f) * k_scale.back;
            numbers[CHUNK + t] = d * (MODEL ? memory.inverse_length[1][t] : 1.0f) * q_scale.back;
            numbers[2 * CHUNK + t] = k_scale.to;
            numbers[3 * CHUNK + t] = q_scale.to;
            if (MODEL && t == CHUNK - 1) numbers[4 * CHUNK] = d;
        }
        for (int h = 0; h < 2; h++) {
            const int row = group * 16 + g + h * 8;
            // Only Fix is aged. Scaled keys get multiplied by X, so X has to carry the inverse scale.
            float age = 1.0f;
            if (!of_q) {
                age = exp2_fast(decay[CHUNK - 1] - decay[row]) * power_of_two(memory.exponent[0][row]).back;
                if constexpr (MODEL) age *= memory.inverse_length[0][row];
            }
            for (int n = 0; n < CHUNK / 8; n++)
                *(uint32_t*)(to + of_q * SQUARE + row * SMALL + n * 16 + j * 4) =
                    BF16::pack(c[n][2 * h] * age, c[n][2 * h + 1] * age);
        }
        written = a.ready + at_chunk;
        item = next;
        __syncthreads();  // the next chunk overwrites the decay and the lengths
    }
    tell();
}

static constexpr int SET = CHUNK * (D * 2 + 2 * CHUNK * 2 + 16);  // K, Fix, Mix and 4 floats per token
static constexpr int STREAM_MEMORY = 2 * SET + CHUNK * (D * 2 + SLICE * 2);  // and one Q and V

// Step 2, for SLICE columns of S. The two blocks of a pair do the same chunks at about the same time,
// so that what one reads is still in the L2 cache for the other.
template <bool MODEL>
__device__ __forceinline__ void stream(const Args& a, char* memory, int number) {
    static constexpr int ROW = D * 2, SMALL = CHUNK * 2, TOKENS8 = CHUNK / 8, KEYS8 = D / 8;
    // K, Fix, Mix and the numbers come in two sets, so the next chunk loads while this one is worked
    // on. Q and V are finished with early, so one set is enough.
    static constexpr int NUMBERS = 16, V_ROW = SLICE * 2;  // bytes per token
    const uint32_t base = shared_address(memory), q = base + 2 * SET, values = q + CHUNK * ROW;
    const int t = threadIdx.x, lane = t & 31, g = lane >> 2, j = lane & 3, warp = t >> 5;

    const int worker = number, slice = worker % SLICES;
    const Part part = part_of(a, worker / SLICES);
    for (int chain = (int)((part.end - 1) / a.chunks); chain >= (int)(part.begin / a.chunks); chain--) {
        const long long chain_at = (long long)chain * a.chunks;
        const int from_chunk = (int)(max(part.begin, chain_at) - chain_at),
                  to_chunk = (int)(min(part.end, chain_at + a.chunks) - chain_at);
        const int head = chain % a.heads;
        const size_t batch = chain / a.heads, table = batch * a.tokens * a.heads * D * 2;
        // This thread's values: column + 8 * (r >> 1) of S, V and out, for register r of a result.
        const int column = slice * SLICE + warp * 16 + g;

        auto prepared = [&](int chunk) {
            return a.prepared + ((size_t)chain * a.chunks + chunk) * PREPARED_BYTES<MODEL>;
        };
        // Was the chunk ready when this was called? The answer arrives in the background.
        auto look_if_ready = [&](int chunk) {
            return chunk < to_chunk
                       ? *(volatile int*)(a.ready + (size_t)chain * a.chunks + chunk) : 1;
        };
        auto start_update = [&](int chunk, int ready) {
            if (chunk < to_chunk) {
                const uint32_t k = base + (chunk & 1) * SET;
                fetch<THREADS, MODEL>(k, a.k, a, batch, head, chunk * CHUNK);
                if (lane == 0)  // step 1 is nearly always far enough ahead
                    while (ready == 0) ready = look_if_ready(chunk);
                __syncwarp();
                for (int i = t; i < 2 * CHUNK * (SMALL / 16); i += THREADS)  // Fix, and Mix below it
                    copy_async(at(k + CHUNK * ROW, i / (SMALL / 16), i % (SMALL / 16), SMALL),
                               prepared(chunk) + i * 16, 16);
                if (t < CHUNK * NUMBERS / 16)
                    copy_async(k + CHUNK * (ROW + 2 * SMALL) + t * 16,
                               prepared(chunk) + 2 * CHUNK * SMALL + t * 16, 16);
            }
            copy_commit();
        };
        auto start_lookup = [&](int chunk) {
            if (chunk < to_chunk) {
                fetch<THREADS, MODEL>(q, a.q, a, batch, head, chunk * CHUNK);
                for (int i = t; i < CHUNK * (V_ROW / 16); i += THREADS) {
                    const int token = chunk * CHUNK + i / (V_ROW / 16), piece = i % (V_ROW / 16);
                    const bool real = token < a.tokens;
                    const size_t row = (size_t)(real ? token : 0) * a.heads + head;
                    copy_async(at(values, i / (V_ROW / 16), piece, V_ROW),
                               a.v + table + (row * D + slice * SLICE + piece * 8) * 2, real ? 16 : 0);
                }
            }
            copy_commit();
        };

        // Only the last chain of a part can start in the middle. Wait for the block that began it.
        if (from_chunk > 0) {
            if (t == 0)
                while (*(volatile int*)(a.handed_over + chain * SLICES + slice) == 0) {}
            __syncthreads();
            __threadfence();
        }
        // S^T in 32 bits: 16 columns of S by all 128 of its rows.
        float state[KEYS8][4];
        const size_t state_at = (size_t)chain * D * D;
        const float* state_from = from_chunk > 0 ? a.state_out : a.state_in;
        for (int n = 0; n < KEYS8; n++)
            for (int r = 0; r < 4; r++) {
                const int row = n * 8 + j * 2 + (r & 1);
                // Volatile, because another block may have only just written it.
                state[n][r] = state_from ? *(const volatile float*)(state_from + state_at + row * D + column
                                                                    + (r >> 1) * 8) : 0.0f;
            }
        start_update(from_chunk, 0);
        int next_ready = look_if_ready(from_chunk + 1);
        start_lookup(from_chunk);

        for (int chunk = from_chunk; chunk < to_chunk; chunk++) {
            const uint32_t k = base + (chunk & 1) * SET, fix = k + CHUNK * ROW, mix = fix + CHUNK * SMALL;
            // d, divided by the scales of the keys and of the queries. Then the scales.
            const float* k_decay = (const float*)(memory + (chunk & 1) * SET + CHUNK * (ROW + 2 * SMALL));
            const float* q_decay = k_decay + CHUNK;
            // V on its side, laid out like a result: two results of two pairs at a time.
            auto load_v = [&](uint32_t (&v)[TOKENS8][2]) {
                for (int n = 0; n < TOKENS8; n += 2) {
                    uint32_t b[4];
                    ldmatrix_transposed(b, at(values, (n + (lane >> 4)) * 8 + (lane & 7),
                                              warp * 2 + ((lane >> 3) & 1), V_ROW));
                    v[n][0] = b[0], v[n][1] = b[1], v[n + 1][0] = b[2], v[n + 1][1] = b[3];
                }
            };
            float last_d = 0.0f;
            if constexpr (MODEL)
                last_d = *(const volatile float*)(prepared(chunk) + 2 * CHUNK * SMALL + CHUNK * NUMBERS);
            copy_wait<0>();
            __syncthreads();  // this chunk has arrived, and nobody needs the last one's K, Fix and Mix
            convert<THREADS>(k, k_decay + 2 * CHUNK);
            convert<THREADS>(q, k_decay + 3 * CHUNK);
            __syncthreads();
            start_update(chunk + 1, next_ready);
            next_ready = look_if_ready(chunk + 2);

            // K S0 and Q S0, both on their side, sharing the rounded copy of S.
            float wrong[TOKENS8][4] = {}, y[TOKENS8][4] = {};
            uint32_t v[TOKENS8][2];
            Scale scale[2];
            uint32_t ks[TOKENS8][2] = {}, qs[TOKENS8][2] = {};
            scale_rows(scale, state);
            for (int i = 0; i < D / 16; i++) {
                uint32_t s[4];
                as_left_half(s, state[2 * i], state[2 * i + 1], scale);
                add_step_half(ks, s, k, i);
                add_step_half(qs, s, q, i);
            }
            load_v(v);
            // R = V - d K S0, and the first part of out. Here the scales are taken off again.
            for (int n = 0; n < TOKENS8; n++)
                for (int h = 0; h < 2; h++) {
                    const int token = n * 8 + j * 2;
                    const float2 from_k = unpack_half(ks[n][h]), from_q = unpack_half(qs[n][h]);
                    const float back = scale[h].back;
                    wrong[n][2 * h] = __uint_as_float(v[n][h] << 16) - k_decay[token] * (from_k.x * back);
                    wrong[n][2 * h + 1] = __uint_as_float(v[n][h] & 0xffff0000u) - k_decay[token + 1] * (from_k.y * back);
                    y[n][2 * h] = q_decay[token] * (from_q.x * back);
                    y[n][2 * h + 1] = q_decay[token + 1] * (from_q.y * back);
                }
            // out = d Q S0 + Mix R and X = Fix R. Fix and Mix are zero above the diagonal, so the
            // second half of R can't touch the first half of the tokens. One after the other, because
            // out is then gone from the registers before X needs some.
            uint32_t r_left[CHUNK / 16][4];
            for (int i = 0; i < CHUNK / 16; i++) as_left(r_left[i], wrong[2 * i], wrong[2 * i + 1]);
            __syncthreads();  // everyone is done with Q and V
            start_lookup(chunk + 1);
            for (int i = 0; i < CHUNK / 16; i++) add_step(y, r_left[i], mix, SMALL, i, 2 * i);
            const size_t next_token = (size_t)a.heads * D * 2;  // bytes
            int token = chunk * CHUNK + j * 2;
            char* to = a.out + table + (((size_t)token * a.heads + head) * D + column) * 2;
            for (int n = 0; n < TOKENS8; n++) {
                for (int h = 0; h < 2; h++) {
                    const uint32_t two = BF16::pack(y[n][2 * h] * a.scale, y[n][2 * h + 1] * a.scale);
                    if (token < a.tokens) *(uint16_t*)(to + h * 16) = two;
                    if (token + 1 < a.tokens) *(uint16_t*)(to + next_token + h * 16) = two >> 16;
                }
                token += 8, to += 8 * next_token;
                // Hides the sum from the compiler, which would keep all the addresses in registers.
                asm volatile("" : "+l"(to));
            }
            float x[TOKENS8][4] = {};
            for (int i = 0; i < CHUNK / 16; i++) add_step(x, r_left[i], fix, SMALL, i, 2 * i);

            // S^T = d S0^T + X^T K
            const float d = MODEL ? last_d : k_decay[CHUNK - 1] * k_decay[3 * CHUNK - 1];
            // Only the product is in 16 bits, S itself keeps its 32.
            scale_rows(scale, x);
            uint32_t left[CHUNK / 16][4];
            for (int i = 0; i < CHUNK / 16; i++) as_left_half(left[i], x[2 * i], x[2 * i + 1], scale);
            static constexpr int PART = KEYS8 / 2;  // half of the rows of S at a time, to save registers
            for (int from = 0; from < KEYS8; from += PART) {
                uint32_t sum[PART][2] = {};
                for (int i = 0; i < CHUNK / 16; i++)
                    for (int n = 0; n < PART; n += 2) {
                        uint32_t b[4];
                        ldmatrix_transposed(b, at(k, i * 16 + ((lane >> 3) & 1) * 8 + (lane & 7),
                                                  from + n + (lane >> 4), ROW));
                        mma_half(sum[n], left[i], b[0], b[1]);
                        mma_half(sum[n + 1], left[i], b[2], b[3]);
                    }
                for (int n = 0; n < PART; n++)
                    for (int h = 0; h < 2; h++) {
                        const float2 add = unpack_half(sum[n][h]);
                        float(&old)[4] = state[from + n];
                        old[2 * h] = old[2 * h] * d + add.x * scale[h].back;
                        old[2 * h + 1] = old[2 * h + 1] * d + add.y * scale[h].back;
                    }
            }
        }
        for (int n = 0; n < KEYS8; n++)
            for (int r = 0; r < 4; r++) {
                const int row = n * 8 + j * 2 + (r & 1);
                a.state_out[state_at + row * D + column + (r >> 1) * 8] = state[n][r];
            }
        if (to_chunk < a.chunks) {  // another block has the rest, and may be waiting
            __threadfence();
            __syncthreads();
            if (t == 0) *(volatile int*)(a.handed_over + chain * SLICES + slice) = 1;
        }
        __syncthreads();  // the next chain uses the same shared memory
    }
}

// `preparers` blocks do step 1 and the others step 2, all at once, and step 2 waits for step 1. CUDA
// doesn't promise to start blocks in order, so a block finds out what to do when it starts (added by
// hand, the agent's version went by blockIdx). Why no block can wait forever, whatever the order:
//   1. Step 1 never waits for another block. Its blocks take chunks from one queue until it's empty and
//      mark each when it's done, so a single one of them is enough to get all chunks done.
//   2. The first block on each SM does step 1, as long as more are needed. So the very first block does,
//      and when a block of step 2 exists, one of step 1 has started.
//   3. The others get the numbers of step 2 in the order in which they start. They only wait for step 1
//      and for lower numbers, which are running or done. So they all finish, one number after the other.
//   4. Nobody waits for a block that hasn't started. If only some fit on the chip, they finish and make
//      room for the rest.
// This needs one thing from the chip: a block that has started keeps running.
// The launch bounds make the compiler use few enough registers for three blocks per SM on a chip with
// 64K registers in each: one for step 1 and two for step 2.
template <bool MODEL>
__global__ __launch_bounds__(THREADS, 3) void gated_deltanet_blocks(Args a) {
    static constexpr int BYTES =
        STREAM_MEMORY > sizeof(PrepareMemory) ? STREAM_MEMORY : sizeof(PrepareMemory);
    __shared__ __align__(16) char memory[BYTES];
    int& shared = *reinterpret_cast<int*>(memory);
    if (threadIdx.x == 0) {
        uint32_t sm;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
        const bool first = atomicAdd(a.on_sm + sm % MOST_SMS, 1) == 0;
        const int streams = a.pairs * SLICES;
        int number = -1;  // of step 2, or -1 for step 1. There are as many blocks as places in all
        if (!first || atomicAdd(a.started, 1) >= a.preparers) {
            number = atomicAdd(a.started + 1, 1);
            if (number >= streams) number = -1;
        }
        shared = number;
    }
    __syncthreads();
    const int number = shared;
    __syncthreads();  // the memory is used for other things from here on
    if (number < 0)
        prepare<MODEL>(a, *reinterpret_cast<PrepareMemory*>(memory));
    else
        stream<MODEL>(a, memory, number);
}

// Tells the caller how much memory `prepared` needs.
extern "C" size_t workspace_bytes(int batch, int tokens, int heads) {
    return (size_t)batch * heads * ((tokens + CHUNK - 1) / CHUNK) * PREPARED
           + (size_t)batch * heads * ((tokens + CHUNK - 1) / CHUNK + SLICES) * sizeof(int)  // flags
           + COUNTERS * sizeof(int);
}
extern "C" size_t workspace_bytes_in_a_model(int batch, int tokens, int heads) {
    return workspace_bytes(batch, tokens, heads)
           + (size_t)batch * heads * ((tokens + CHUNK - 1) / CHUNK) * (PREPARED_MODEL - PREPARED);
}

template <bool MODEL>
static int launch(const void* q, const void* k, const void* v, const float* gate, const void* beta,
                  const float* state_in, void* out, float* state_out, void* prepared, int batch,
                  int tokens, int heads, int key_heads, int normalize, float scale,
                  cudaStream_t stream_) {
    const int chunks = (tokens + CHUNK - 1) / CHUNK, chains = batch * heads;
    if (chains <= 0 || chunks <= 0) return cudaErrorInvalidValue;
    const size_t all = (size_t)chains * chunks;
    int* ready = (int*)((char*)prepared + all * PREPARED_BYTES<MODEL>);
    static const int2 room = [] {
        int device = 0, sms = 0, blocks = 0;
        cudaGetDevice(&device);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, gated_deltanet_blocks<MODEL>, THREADS, 0);
        return make_int2(sms, blocks);
    }();
    // On every SM one block for step 1, and as many for step 2 as still fit. Fewer if there aren't
    // enough chains, because a part can't be shorter than a chain.
    const int sms = room.x, per_sm = min(max(room.y - 1, 1), max(chains * SLICES / sms, 1));
    const int pairs = max(min(sms * per_sm / SLICES, chains), 1);
    const int preparers = (int)min((size_t)sms, all);
    int* counters = ready + all + (size_t)chains * SLICES;
    Args a{(const char*)q, (const char*)k, (const char*)v, (const char*)beta, gate, state_in,
           (char*)out, state_out, (char*)prepared, tokens, heads, chunks, chains, scale, key_heads,
           normalize, ready, ready + all, counters, counters + 1, counters + 3, preparers, pairs};
    const cudaError_t cleared =
        cudaMemsetAsync(ready, 0, (all + (size_t)chains * SLICES + COUNTERS) * sizeof(int), stream_);
    if (cleared != cudaSuccess) return cleared;
    gated_deltanet_blocks<MODEL><<<preparers + pairs * SLICES, THREADS, 0, stream_>>>(a);
    return cudaGetLastError();
}

extern "C" int gated_deltanet(const void* q, const void* k, const void* v, const float* gate,
                              const void* beta, const float* state_in, void* out, float* state_out,
                              void* prepared, int batch, int tokens, int heads, float scale,
                              cudaStream_t stream_) {
    return launch<false>(q, k, v, gate, beta, state_in, out, state_out, prepared, batch, tokens,
                         heads, heads, 0, scale, stream_);
}

// See the top: key_heads divides heads, and with `normalize` the rows of q and k count as if they had
// length 1.
extern "C" int gated_deltanet_in_a_model(const void* q, const void* k, const void* v,
                                         const float* gate, const void* beta, const float* state_in,
                                         void* out, float* state_out, void* prepared, int batch,
                                         int tokens, int heads, int key_heads, int normalize,
                                         float scale, cudaStream_t stream_) {
    return launch<true>(q, k, v, gate, beta, state_in, out, state_out, prepared, batch, tokens,
                        heads, key_heads, normalize, scale, stream_);
}
