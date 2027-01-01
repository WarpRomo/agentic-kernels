# Flash Attention on a CPU, without help

One agent, two tries, four quick timings, and about 162,000 new tokens, counted from its log (Claude Code's own number, 47,000, leaves out most of what is loaded again after waits). It started from the plain CPU kernel and got none of our other kernels or lessons. This was a check before a comparison:
[what it was for, and what it says](../../../loop/LEARNED.md).

Raced against [our best CPU kernel](../../kernels/cpu/v1_agents.cpp) each in a program of its own, its first try was **0.96x** as fast. That is the average of three starts (0.98x, 0.99x and 0.91x), each over 16 sizes.
With each size's median time over the starts, it's 0.99x, because that leaves out most of the slow third start.
[Raw numbers](../../results/core-ultra-7-cpu-alone.json)

2 attempts, 0 failed. Speeds are compared with the kernel the run started from, in quick timings.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="attempts-dark.svg">
  <img alt="Speed of every try" src="attempts-light.svg" width="600">
</picture>

| # | Round | Idea | Lessons used | Result |
|---:|---:|---|---|---|
| 1 | 1 | Packed blocks, 6x16 inner loop, vector exp, shared work queue |  | **[18.31x](attempts/01.cpp), new best** |
| 2 | 1 | No barrier after packing, output pages in batches, bigger query groups |  | [19.06x](attempts/02.cpp) |

## What the agents learned

**flash-attention/cpu/1** (do): Treat attention as two small matrix products with a softmax in between, over blocks of keys that fit the caches, with one register-filling inner loop for both. With a vector exp and shared work this was 18x the plain loop.
- Why: Nearly all arithmetic is in the two products. Keeping the sums in registers and the packed data in near cache lets the multiply-add units work on full vectors. The parts were tried together, so their separate shares are not known.
- How: Convert K and V to 32-bit floats once per head, K in groups of 16 keys by channel, V in groups of 16 channels by key. Take 48 queries, scaled by 1/sqrt(D). For each block of 256 keys: compute scores for 6 queries by 16 keys at a time; find each row's best score; if it rose, scale that row's sums and total down; take exp of score minus best; add weights times V with the same 6 by 16 loop. Divide by the total at the end. With a mask, do the last few keys of each 6 queries row by row. Let threads take query groups from a shared counter, smaller near the end.
- Should hold when: Should hold on any chip with vector registers and caches. Pick the tile so sums plus 3 spare registers fill the register file, and the key block so 16 channels of V take about half of L1. Check that the inner loop does not use the stack.
- Measured: cpu: helped (18.31x)
- Status: seen in one run only

**flash-attention/cpu/2** (avoid): Don't expect a gain from dropping the barrier after packing, asking for output pages in batches and doubling the query group to 96, all together: it measured 1.00x against the same kernel without them.
- Why: The cause was not isolated. A look with the products and softmax left out still took 2.3 ms at 512 x64, but these changes did not clearly lower the time there. One possible reason is waking and joining all threads, which they leave in place.
- How: What was tried: a counter of packed parts per head instead of a barrier, so a head waits only for its own parts; one system request per head for the output's pages before writing; groups of 16 tiles of 6 queries instead of 8. All three went into one try, so one may help while another hurts. To learn more, try them one at a time, and first time an empty parallel region and the page requests separately.
- Should hold when: Seen on 20 mixed cores under a virtual machine, where the same kernel took 2.7 to 4.7 ms at 512 x64 in different runs. It may differ with many more cores or slower barriers. Notice it by timing a kernel with the arithmetic left out.
- Measured: cpu: no effect (1.00x)
- Status: a warning from one run. Later tries that heed it don't test it

