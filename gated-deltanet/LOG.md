# What was tried

Milliseconds, from `results/rtx5060-laptop-versions.json` (15 rounds).

| | Idea | 4,096 tokens, 16 heads | 4,096 tokens, 32 heads | 4 texts of 4,096, 32 heads |
|---|---|---:|---:|---:|
| v1 | Two steps: prepare all chunks at once, then go through them in order | 1.185 | 2.149 | 8.166 |
| v2 | Unroll the small matrix inversion | 0.858 | 1.470 | 5.438 |
| v3 | Do the decay work in step 1 | 0.750 | 1.302 | 4.920 |
| v4 | Cut each head into 2 slices, not 4 | 0.768 | 1.233 | 4.245 |

- **v1 first asked for up to 117 KB of on-chip memory.** The limit is 48 KB. Chunks of 32 tokens instead of 64 fixed
  it. Q is loaded later than K, so it needs only one copy.
- **v1's inversion was slow because every read waited for the last.** Step 1 took nearly half the time
  with very little math in it. Unrolling the loop lets the reads overlap, and step 1 got about 3x faster.
- **Loading was about a third of step 2.** In v3 each slice of a head loads the same K and Q again. Fewer, wider
  slices load less. That helps most with many heads, and does nothing with 16 heads and one text.
- **Reading memory in order didn't help.** Letting neighbouring blocks take neighbouring heads made no difference,
  so it wasn't kept.
- **A lead that wasn't one.** At first v4 looked ahead of FlashQLA in every test. Part of that was the time
  Python needs to start FlashQLA's separate steps. The benchmark now lines all the work up first.

## The agent loop

v5 came from [a run of the agent loop](runs/first/) that started from v4. Its best quick timing was 1.041x, and the full race
gave 1.03x to 1.17x. The main lessons:

- **Keeping the state in registers** gave only 1% by itself, but it made room for what came next.
- **16-bit sums looked slower with many blocks per SM,** so v5 has both and picks one. That turned out wrong for v5's own code: 16-bit
  is faster everywhere there. The version the agent had measured needed 171 registers per thread, and v5 needs 168.
- **One pass instead of two steps lost every time** (0.72x and 0.78x), though it reads K and Q only once.
- **Working in windows that fit the L2 cache lost too** (0.80x and 0.85x).
- **Nobody timed the two steps separately,** so most explanations are guesses. Three agents asked for that.

## v6: both steps at once

v6 came from [one agent in one round](runs/questions/) that started from v5: 4 tries, 8 quick looks, about 234,000 new tokens.

- **What it found:** step 1 took about a fifth of the time, and step 2 waited for it. Now blocks of both steps run at the same time, and step 1 stays just ahead. That gave 1.05x.
- **Three blocks per SM:** with 168 registers per thread instead of 172, one more block fits. Together with loading the next chunk earlier, that gave 1.16x.
- **16-bit sums everywhere,** which the kernel's own comments had already shown to be safe.
- **What failed:** only evening out the work (0.90x), and splitting each block of step 1 in two (0.88x).

**The part changed by hand.** Blocks of step 2 wait for other blocks. In the agent's version that was safe only if the GPU starts blocks in order of their numbers, and CUDA doesn't promise that. Now a block finds out what to do when it starts,
and step 1 takes its chunks from a queue. Nothing can wait forever then, in any order, also if only some blocks fit at once. Why is written at the end of [the kernel](kernels/nvidia/v6_one_launch.cu). It needs one thing from the GPU: a block that has
started keeps running. We also went through every start order in a small model with up to 3 heads and 3 chunks: blocks got stuck in 0 of 88 setups, and with the agent's rule in 71. A simpler fix, one counter for all
blocks, was safe too, but it cost all of the gain, because two blocks of step 1 could land on the same SM.

**Slower with many heads:** 4 to 8% behind v5 with 64 heads or more over all texts, so the PyTorch function uses v5 there.

## Similar keys

The tests had random keys and equal keys, but no similar ones, where every token corrects almost all earlier ones. Now they do. When such
a memory also never fades, 16-bit numbers get tight. The output's error on 256 tokens, over three random inputs:

| Kernel | Error |
|---|---|
| flash-linear-attention's own (commit 5f3f99b) | 2.05 to 2.12% |
| FlashQLA (commit fd1f14f) | 1.28 to 1.31% |
| v5 | 0.86 to 0.87% |
| One token at a time in 32 bits, storing 16-bit results | 0.28% |

So this case has a limit of 1% instead of 0.6%. All five CUDA kernels and the three C kernels for the NPU pass.

## Graphs for the Intel NPU

A graph can use the NPU's matrix hardware, which is good at large matrix products and slow at many small steps. The plain method is all small steps: one token after
the other. So the best form takes 128 tokens at once. It works out how those tokens affect each other, inverts that triangular matrix by joining neighbouring pieces (1, 2, 4, ... 128 tokens), and
then changes the state once per block, all in large products.

- **Blocks are 19x as fast as the plain graph** on average over 7 sizes, 15 to 27x per size. Three agents found blocks too, each on its own. [Their graphs](runs/npu-graph/) solve each block in a similar way.
- **Long runs pay:** every run has a fixed cost of about 0.25 ms, so one graph covers up to 1,024 tokens.
- **The compiler was the hard part.** It turned several right graphs into wrong ones. [Known faults](../chips.toml), [and how we noticed](../loop/LEARNED.md).

## Would a faster kernel help a whole model?

Hardly, when it reads. Qwen3.5-0.8B uses Gated DeltaNet in 18 of its 24 layers, but most of its time goes into other matrix products. We timed the model with its real layer sizes, random weights and FlashQLA's kernel on
the RTX 5060, and again with that step for free ([script](bench/qwen_share.py), [numbers](results/qwen-share.json)):

| | Whole model | With Gated DeltaNet for free | Its share |
|---|---:|---:|---:|
| Read 1,024 tokens | 64.1 ms | 59.7 ms | 7% |
| Read 4,096 tokens | 271 ms | 251 ms | 7% |
| Read 16,384 tokens | 1,353 ms | 1,268 ms | 6% |
| Write one token | 28.9 ms | 21.7 ms | 25% |

- **Reading:** we expected v5 to make the whole model about 1% faster. Later we built ours in, and [it was 1 to 3%](RESULTS.md#called-from-pytorch).
- **Writing:** the 25% come from Transformers' slow fallback, which runs many small steps from Python for each token. One kernel for that step would save most of it, but flash-linear-attention already has one. It wasn't installed here.
- This is Hugging Face's model code, which has its own overhead. In a faster engine the shares will differ.

## Called from a model

A model calls this step differently from our tests: its keys aren't scaled yet, and heads share them. Preparing that in PyTorch took longer than v5's whole lead: 9.8 ms per call at 16,384 tokens and 32 heads, compared with FlashQLA's 4.4.
Now v5 does both itself, in 3.5 ms. This part was written by hand, after the agents' run.

**A fault that only shows when the GPU's memory is full.** Calls then took 3.1 ms instead of 1.7. One line read `c[n][r]` with an `n` known only at run time. For that, the compiler puts the whole array on a stack in GPU memory, 64 bytes per
thread. When memory ran out, calls got slow and stayed slow, probably because that stack was moved to the computer's memory. Without the stack the slowdown is gone. `python -m gdn.build <kernel> --arch sm_120 --report` shows a stack as
"cumulative stack size", and a kernel like this should have none.

## Next

- Make v6 as fast as v5 with many heads, so that one kernel is enough.
- Step 1 reads Q only to compute Mix. Doing that in step 2 would save memory traffic but add math.
- Texts of different lengths in one batch.
- A second chip.
