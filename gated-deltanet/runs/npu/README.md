# What the agents tried

12 attempts, 7 failed. Speeds are compared with the kernel the run started from, in quick timings.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="attempts-dark.svg">
  <img alt="Speed of every attempt" src="attempts-light.svg" width="600">
</picture>

| # | Round | Idea | Lessons used | Result |
|---:|---:|---|---|---|
| 1 | 1 | Blocks of 8 tokens in FP32 vectors, state read and written once per block |  | [doesn't compile](attempts/01.c) |
| 2 | 1 | Blocks of 8 tokens in FP32 vectors, state read and written once per block |  | [wrong answers](attempts/02.c) |
| 3 | 1 | Blocks of 8 tokens in FP32 vectors, state read and written once per block |  | [wrong answers](attempts/03.c) |
| 4 | 1 | Blocks of 8 tokens in FP32 vectors, state read and written once per block |  | **[14.60x](attempts/04.c), new best** |
| 5 | 1 | Four rows per round in both state loops, less waiting between additions |  | [13.91x](attempts/05.c) |
| 6 | 2 | FP16 vectors of 8, with scaled state and short sums | gated-deltanet/npu/1, gated-deltanet/npu/2, gated-deltanet/npu/3, gated-deltanet/npu/4 | [doesn't compile](attempts/06.c) |
| 7 | 2 | FP16 vectors of 8, with scaled state and short sums | gated-deltanet/npu/1, gated-deltanet/npu/2, gated-deltanet/npu/3, gated-deltanet/npu/4 | [doesn't compile](attempts/07.c) |
| 8 | 2 | FP16 vectors of 8, with scaled state and short sums | gated-deltanet/npu/1, gated-deltanet/npu/2, gated-deltanet/npu/3, gated-deltanet/npu/4 | [doesn't compile](attempts/08.c) |
| 9 | 2 | Convert FP16 with integer vectors, spread and multiply keys in vectors | gated-deltanet/npu/1, gated-deltanet/npu/2, gated-deltanet/npu/4 | [wrong answers](attempts/09.c) |
| 10 | 2 | Convert FP16 with integer vectors, spread and multiply keys in vectors | gated-deltanet/npu/1, gated-deltanet/npu/2, gated-deltanet/npu/4 | **[16.74x](attempts/10.c), new best** |
| 11 | 2 | Read the state for keys, then queries, 4 rows per round | gated-deltanet/npu/1, gated-deltanet/npu/2, gated-deltanet/npu/3 | **[17.42x](attempts/11.c), new best** |
| 12 | 2 | Write the state 4 rows per round, one sum per row | gated-deltanet/npu/1, gated-deltanet/npu/2, gated-deltanet/npu/3 | [15.25x](attempts/12.c) |

## What the agents learned

**gated-deltanet/npu/1** (do): Handle 8 tokens per block: read the big state once for all their keys and queries, solve how the tokens affect each other in a small table, then write the state once.
- Why: Token by token, the state is walked several times per token with loads and stores each time. In a block, one load serves 16 multiply-adds and one store takes 8 corrections. Together with vectors and splats this gave 14.6x; the parts were not timed apart.
- How: 1. Get the products of the block's keys with its keys and queries, times the decay between the two tokens. 2. For one vector of state columns, go down all rows, summing 8 recalls and 8 lookups in registers. 3. Multiply each by the decay so far. 4. In token order, get the correction from value minus recall, and add its share to later recalls and to its own and later lookups. 5. Go down the rows again: old state times the block's decay plus the 8 corrections, each faded to the block's end. 6. Give missing tokens of a short block zero keys, queries and rates, and decay 1.
- Should hold when: Should hold wherever loads and stores of the state cost about as much as arithmetic. Choose the block so that two sums per token plus the state fit in the registers. If a bigger block is no faster, the arithmetic is already the limit.
- Measured: npu: helped (14.60x), failed, failed, failed, wrong answers, helped (1.13x), helped (1.06x), hurt (0.87x)
- On npu it carried over. Kept in all versions, up to 17.42x. Not timed against other block sizes.

**gated-deltanet/npu/2** (do): Write the vectors by hand and store each key and query number already repeated across a vector in spare on-chip memory.
- Why: The compiler leaves plain loops one number at a time. With repeated numbers in memory, the hot loops are only vector loads, multiplies and adds, with no shuffles or conversions. It was part of the 14.6x and was not timed apart.
- How: 1. At the start of a block, convert its keys and queries to FP32, laid out by channel and then by token. 2. Compute the small table of products from this compact form. 3. Spread it in place into vectors holding one number each, going from the end to the start so nothing is overwritten before it is read. 4. In the state loops, walk these vectors in order. 8 tokens of keys and queries fill 32 KB, exactly the free end of the output block.
- Should hold when: Holds on chips with fast local memory and narrow vectors. With wide vectors the repeated copy gets too big; use a load that repeats a number, if there is one. Notice it by the copy no longer fitting in fast memory.
- Measured: npu: helped (14.60x), failed, failed, failed, wrong answers, helped (1.13x), helped (1.06x), hurt (0.87x)
- On npu it carried over. Kept the repeated copies. Making them with vector conversions and shuffles, not one by one, was part of a 1.15x gain.

**gated-deltanet/npu/3** (avoid): Don't unroll the state loops to 4 rows per round once 16 sums already run side by side; it was 5 to 7% slower than 1 row for reading and 2 for writing.
- Why: 16 separate sums probably already keep the arithmetic busy, so unrolling adds little. More live values may force the compiler to spill registers. The cause was not measured, and both loops were changed together, along with small changes to scalars.
- How: Keep the reading loop at one state row per round with 16 sums, and the updating loop at two rows with two sums each. If you want to try more, change only one of the loops per try, count the values alive at once against the number of registers, and compare the times.
- Should hold when: Likely wherever about 25 or more of the registers are already in use. On a chip with more registers or slower additions, more rows may help. Notice it by the time per token going up after unrolling.
- Measured: npu: hurt (0.93x), failed, failed, failed, helped (1.06x), hurt (0.87x)
- On npu it carried over. True for writing: 4 rows were slower again (0.87x, tried alone). For reading, 4 rows helped (1.04x) once the 16 sums were split into two passes of 8.

**gated-deltanet/npu/4** (avoid): Don't rely on 4-wide FP16 vectors for conversion on this chip without a test; the version using them gave NaN everywhere, and one with only scalar FP16 conversions was right.
- Why: The compiler may handle these half-size vectors wrongly. This is a suspicion: the working version also changed how the key products were computed and how short blocks were filled, so the cause was not isolated.
- How: 1. Read and write FP16 one number at a time, as the plain kernel does, and build FP32 vectors from the results. 2. Do each conversion once per block, outside the loops over the state, so it costs little. 3. If you want vector conversions, bring them back in one place at a time on a version known to be right, so that a wrong answer names its cause.
- Should hold when: May be special to this compiler. On other chips vector conversion is normally fine and faster. Notice trouble by NaN or wrong output at one token, when the memory check on the processor reports nothing.
- Measured: npu: wrong answers, helped (14.60x), failed, failed, failed, wrong answers, helped (1.13x)
- On npu it carried over. A compiler error shows integer arithmetic on FP16 vectors, which probably explains the NaN. Conversion with integer vectors works and is faster than one by one.

**gated-deltanet/npu/5** (do): Convert FP16 to and from FP32 four numbers at a time with integer vector shifts, and make the repeated copies of keys and queries with shuffles, instead of one number at a time.
- Why: The one-by-one conversions, copies and key products around the state loops cost more than expected. Doing them in vectors raised the speed from 14.60x to 16.74x (1.15x) with the state loops unchanged. The three parts were not timed apart.
- How: 1. Load 8 FP16 numbers as short integers; interleave half of them with zeros, so each sits at the top of a 32-bit integer. 2. Shift right by 3, keep sign and number bits, read as FP32 and multiply by 2 to the power 112. Give infinity and NaN the largest exponent. 3. Shuffle each number into its own repeated vector. 4. For the way back, subtract the exponent offset, add half of the last kept digit, shift right by 13, clamp both ends and put the sign back. 5. For the key products, build a vector of 4 tokens' keys from the repeated copies and use the same loop as for the state. Tiny FP16 numbers may become zero.
- Should hold when: Where the compiler converts FP16 only one number at a time. With working vector conversions, use those. Notice it when total time is well above what the state loops' arithmetic explains.
- Measured: npu: helped (1.13x)

**gated-deltanet/npu/6** (do): Read the state in two passes per group of columns, first for the 8 keys, then for the 8 queries, with 4 rows per round, instead of one pass with 16 sums and 1 row per round.
- Why: It raised the speed from 16.74x to 17.42x. Probably 8 sums leave registers free for 4 rows, so there is less loop overhead per multiply-add. The state is loaded twice, but loads don't seem to be the limit. The cause was not measured.
- How: 1. For one vector of state columns, set 8 sums to zero. 2. Go down the rows 4 at a time: load 4 state vectors, and add their products with the 8 tokens' keys to the 8 sums. 3. Go back to the top and do the same for the 8 queries. 4. Continue with the corrections as before. Leave the loop that writes the state as it is, and time this change alone.
- Should hold when: Where registers are few (about 32) and arithmetic, not loading, is the limit. With many registers, one pass with several rows may be better. If loading the state is slow, the second pass may cost more than it saves.
- Measured: npu: helped (1.06x)

**gated-deltanet/npu/7** (avoid): Don't write the state 4 rows per round with one running sum per row; 2 rows per round with two sums per row was faster.
- Why: The change alone lowered the speed from 17.42x to 15.25x (0.87x), though the arithmetic is the same and fewer values are alive. Probably the one long chain of 9 additions per row makes additions wait. The cause was not measured.
- How: Keep two rows per round. For each row, put the faded old state and 4 corrections in one sum and the other 4 corrections in a second sum, and add the two just before storing. If you try another shape, change only this loop and time it alone: counting registers was not enough to predict the result here.
- Should hold when: Likely where additions take several cycles and the compiler doesn't reorder them. On chips with short additions or hardware that reorders instructions it may not matter. Notice it by the time going up although the number of operations is the same.
- Measured: npu: hurt (0.87x)

**gated-deltanet/npu/8** (avoid): Don't plan on FP16 vector arithmetic on this chip under these rules: the compiler treats vectors of its FP16 storage type as integers, and no other FP16 type was accepted by both compilers.
- Why: The compiler crashed on an integer multiplication that should have been FP16. The standard FP16 type is not supported for this chip, and Intel's own type name is unknown to gcc, which checks the kernel first. So FP16 vectors were never timed.
- How: 1. Use the FP16 storage type only for single numbers, or read its bits as short integers. 2. Do all vector arithmetic in FP32. 3. On another chip, first compile a tiny change that multiplies two FP16 vectors, before rewriting the kernel. 4. If FP16 vectors do work there, they could halve the arithmetic; then check the accuracy of long sums and of the carried state.
- Should hold when: Special to this compiler and to the rule that the same file must also compile with gcc. Notice it by a compiler error that mixes integer and half types, or by NaN from vector conversions that are right on the processor.
- Measured: npu: failed, failed, failed

