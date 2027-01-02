# Gated DeltaNet on an RTX 5060, with questions about the math allowed

One agent, four tries, eight quick looks, and about 234,000 new tokens, counted from its log (Claude Code's own number, 149,000, leaves out most of what is loaded again after waits). It started from v5 and got no lessons. It could ask four questions
about its math, and [asked none](../../../loop/LEARNED.md).

**Don't copy the first lesson as it is.** It lets blocks wait for blocks with a lower number, which is only safe if the GPU starts them in order, and CUDA doesn't promise that. The published kernel v6 is try 3 with
[that part changed by hand](../../LOG.md#v6-both-steps-at-once).

4 attempts, 0 failed. Speeds are compared with the kernel the run started from, in quick timings.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="attempts-dark.svg">
  <img alt="Speed of every try" src="attempts-light.svg" width="600">
</picture>

| # | Round | Idea | Lessons used | Result |
|---:|---:|---|---|---|
| 1 | 1 | Equal shares of chunks per SM, handing state over; prefetch V |  | [0.90x](attempts/01.cu) |
| 2 | 1 | Prepare chunks in the same launch, just ahead of the blocks using them |  | **[1.05x](attempts/02.cu), new best** |
| 3 | 1 | Two step-2 blocks per SM in fewer registers; step 1 pipelined |  | **[1.16x](attempts/03.cu), new best** |
| 4 | 1 | Step 1 makes two chunks per block at once, one works while other waits |  | [0.88x](attempts/04.cu) |

## What the agents learned

**gated-deltanet/rtx5060/1** (do): Run the preparation step and the step that carries the state as different blocks of one launch, with the preparation just ahead, instead of one launch after the other.
- Why: Preparation alone took about a fifth of the time and left the state step idle. Together they overlap, and keys and queries that preparation read should still be in the cache. Gains at 16 and 32 heads, a loss at 128 and 256 chains until each SM also had two state blocks.
- How: Give the first blocks, one per SM, the preparation and the rest the state. Cut all chunks of all heads into equal parts, one per pair of state blocks. Number the chunks in the order the state blocks will reach them, and deal them to the preparing blocks. After writing a chunk, a preparing block does a memory fence and a barrier, then sets a flag for it. State blocks read the flag one chunk early and wait if it is unset. Clear all flags before the launch. Only ever wait for blocks with a lower number, so that nothing can hang if not all blocks fit.
- Should hold when: One stage feeds another chunk by chunk and both are long. The chip must start blocks in order and keep them running. You see it if leaving out the second stage still takes a good part of the time. If the state blocks wait for flags, preparation is too slow.
- Measured: rtx5060: helped (1.05x), helped (1.10x)
- Status: seen in one run only
- The same tries also used gated-deltanet/rtx5060/2, so the change may be due to those

**gated-deltanet/rtx5060/2** (do): Keep registers low enough that two state blocks and one preparing block fit on each SM, and load the next chunk's inputs before finishing the current one.
- Why: At 172 registers only two blocks fitted, at 168 three do. With both changes it went from 1.05x to 1.16x, and the large batches went from a loss to no loss. Fewer registers alone gave about 1.07x over the version before it in one quick look at 32 heads.
- How: Work out how many registers per lane allow one more block per SM, and tell the compiler with launch bounds. Then find where most values are alive at once. Here it was the output: finish and store it before computing the correction, and step one address along instead of holding sixteen. In the preparing block, start loading the next chunk's keys, queries, decays and betas as soon as this chunk's first products are done. Put off the fence and the flag for a finished chunk until the next chunk's products are done, so that the wait for memory overlaps with work.
- Should hold when: Chips where registers limit how many blocks run together. Check the compiler's register count against the limit, which goes in steps of 8. The two parts were only tried together at all sizes, so their shares aren't known.
- Measured: rtx5060: helped (1.10x)
- Status: seen in one run only
- The same tries also used gated-deltanet/rtx5060/1, so the change may be due to those

**gated-deltanet/rtx5060/3** (avoid): Don't only even out the work per SM by letting blocks take equal shares of chunks, if the two blocks that share a head then drift apart in time.
- Why: It gave 1.01x at 16 heads, where 6 of 26 SMs had double work, and 0.75x at 128 and 256 chains. Probably the halves of a head no longer read the same keys and queries together, so the cache helped less. This try also changed the number type and block count at large sizes.
- How: What was done: each block got an equal run of chunks, with the two halves of a head as separate tasks, and a head's state handed from one block to another through GPU memory and a flag. If you share work this way, cut it by whole heads and give both halves of a head to a pair of blocks with the same schedule, as the later tries do. Before balancing, send all reads to one head in a quick look: if that is much faster, memory traffic matters too. Here it took 0.71 instead of 0.96 ms at 32 heads.
- Should hold when: Chips where several blocks read the same inputs and GPU memory is close to its limit. Notice it by a time per head that stays the same from few heads to many, although the SMs are loaded less evenly with few.
- Measured: rtx5060: hurt (0.90x)
- Status: a warning from one run. Later tries that heed it don't test it

**gated-deltanet/rtx5060/4** (avoid): Don't split the preparing block into two halves of 64 threads that each do their own chunk, in the hope of hiding waits.
- Why: It fell from 1.16x to 0.88x, slower at every size. The reason wasn't measured. Each chunk has half the threads, its inputs no longer load ahead during the matrix inverse, and barriers with a number chosen at run time may cost more.
- How: What was done: each half had its own shared memory, its own barrier and its own chunks. Keys and queries shared their memory with the inverse, so the next chunk could only start loading at the end. Instead keep all 128 threads on one chunk: two warps for the keys' products and two for the queries', with a separate place for the next keys and queries, so that they arrive during the inverse. If you try halves again, change one of these things at a time and time each in a quick look first.
- Should hold when: Likely on chips where a block's shared memory has no room for a second set of inputs per half. With more room, halves that also load ahead are untested. Notice it in a quick look at one size, which wasn't done before this try.
- Measured: rtx5060: hurt (0.76x)
- Status: a warning from one run. Later tries that heed it don't test it

