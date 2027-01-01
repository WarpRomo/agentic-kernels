# What was tried

## NVIDIA

Milliseconds at 4,096 tokens on the RTX 5060 Laptop, no mask, from `results/rtx5060-laptop-versions.json`
(15 rounds). "D" is the head size.

| | Idea | D 64 | D 128 | Verdict |
|---|---|---:|---:|---|
| v1 | Textbook Flash Attention with matrix units | 8.591 | 8.975 | Good start |
| v2 | Guess the maximum | 8.067 | 8.831 | Kept |
| v3 | Wait for memory less, skip needless mask checks | 8.047 | 8.696 | **Best** |
| v4 | Start the next multiply during the softmax | 8.277 | 9.154 | Slower |

The notes below come from quick tuning runs. Their raw timings weren't saved.

## v1: textbook
It passed every test the first time it ran. With tiles of 64 rows it was 21% slower than PyTorch's Flash backend at
D 128. Halving the tile fixed that: a tile of 64 used so much on-chip memory that fewer
blocks could run at once.

## v2: guess the maximum
The first version was less accurate, and two tests failed. Normally the largest weight is exactly
1, so it never gets rounded. With a guess it does. Dividing by the sum of the *rounded* weights
cancels most of that error.

## Where does the time go?
Parts of v2 were switched off one at a time, at D 128:

| Switched off | Time saved |
|---|---:|
| Copying K and V from GPU memory | 9% |
| Softmax | 6% |
| Loading tiles into registers | 4% |
| Threads waiting for each other | 3% |

The parts overlap, so these don't add up. With copying, waiting and softmax all off it took 7.5 ms, so
that's roughly the floor.

## v3: wait less
Threads now meet once per tile instead of twice, and tiles that need no mask skip the mask
checks. Prefetching further ahead and using wider blocks were also tried, and neither helped.

## v4: overlap
It should have hidden the softmax's delay. But holding two sets of scores took 193 registers
instead of about 165, so fewer threads fit on the chip. **On this GPU, small beats
clever.** It's kept because it may do better on a chip with more room.

## Do the tests catch mistakes?
Six broken copies of v3 were tested.
- Four failed, as they should.
- One passed, which showed that causal attention with fewer keys than queries was never tested.
  That test was added, and the copy now fails.
- One still passes: it raises the overflow limit to 1e30. That's harmless, because a real overflow
  still triggers the correction.

## Hidden checks

`hidden/` mixes what the tests try one at a time, with other sizes. The loop runs it on every new best kernel, and agents never hear about it. A
copy of the Intel GPU's v3 whose reference moves slightly late in long inputs passes all 57 tests and fails here. All kernels tried pass: v0 and v3 on the
Intel GPU, v0 on the CPU, and v1, v3 and v4 on the NVIDIA GPU.

## Intel GPU

Milliseconds at 2,048 tokens, from `results/intel-laptop-gpu-versions.json` (6 rounds).

| | Idea | D 64 | D 128 | D 128, causal |
|---|---|---:|---:|---:|
| v1 | No matrix units: build the multiply from vector instructions | 56.75 | 74.60 | 35.00 |
| v2 | Keep Q in registers as FP16 | 56.90 | 74.23 | 34.78 |
| PyTorch | | 100.58 | 70.52 | 39.40 |

- **v1 passed all 53 tests that existed then on its first run.** They were written for the NVIDIA kernels.
- **The number of rows per thread matters most.** At D 64, 7 rows beat 8 by about 20%. At D 128, 6 rows took more
  than twice as long as 5, probably because the values no longer fit in registers.
- **v2's idea did nothing.** It looked like a win at first, but only because it was tuned at 5 rows
  and v1 wasn't. With the same row counts they tie.
- **A crash at 4,096 tokens** looked like PyTorch's fault. It was ours: under WSL2, one copy of 32 MB or
  more between CPU and GPU crashes the Intel GPU's driver. Copying in 8 MB pieces works.

### The agent loop

v3 for the Intel GPU came from [a run of the agent loop](runs/intel/) on the D 128 cases, starting from v2. Its best quick timing was 1.72x.

- **Bigger reads won:** 256 bytes per request instead of 32, then 512. Packing K a block at a time came along with it, and
  the two were never timed apart.
- **More rows helped only before that.** Rereading Q for every tile made room for 10 rows and gave 1.28x with small reads. With
  big reads it was slower than 5 rows.
- **Asking for data one step early** was slower (0.78x), probably because it needs more registers.
- **Q and the output taking turns in registers** was the worst (0.61x).

### One long run from the plain kernel

v4 for the Intel GPU came from [a second run](runs/intel-long/), with agents that didn't get v1 to v3 or their lessons. They had 10 tries per round,
40 quick timings that don't count as tries, and a journal for the next agent. In all they used about 2.7 million new tokens, much of it the agents' own conversation, loaded again after long waits.

- **The first agent found almost everything:** 18.9x the plain kernel, in 6 tries. It came to the same main ideas as v3: several rows of Q per
  thread, K packed on its side, and one guessed maximum per row. The largest of the first block is what our NVIDIA kernels use too.
- **The second added 2%.** With a mask, 8 rows per thread are best, because 8 divides the 16 keys of a block. Without one, 6 are. The kernel now holds both.
- **A faster conversion was wrong:** widening K and V with integer instructions looked 1% faster, but turns infinities into ordinary
  numbers. The agent found that itself, and checking for infinities cost more than it saved.
- **We planned 8 rounds and stopped after 2,** once we had seen both results. So this doesn't show that a third round would have brought nothing.
- **Against v3:** we had set 1.05x as the bar for "ahead". In three fresh starts on 8 sizes it was 1.03x, on all 16 sizes 1.01x. So: level overall,
  with a clear lead only where there's a mask and 128 channels.

### A fault that every test missed

v4 works on 16 rows of V at a time. When the last block has fewer, it read the last row again for the missing ones, with weight 0. That's harmless
for finite numbers, but 0 times infinity is NaN. So an infinity in the last row came out as NaN.

- **How we found it:** an agent had remarked on infinities during the long run. We then put an infinity or NaN into one row of K or V, and compared every
  kernel with the exact formula on all three chips. Only v4 was wrong, and only for this case.
- **The fix,** written by Claude Code directly, not by the loop: full blocks are read as before, and missing rows count as zeros. It costs nothing: over the 16 tests it came out 0.3% faster than
  the old v4 ([raw numbers](results/intel-laptop-gpu-v4-fix.json), between 2.2% faster and 1.1% slower per test). The tables still show the times from before the fix. The run's folder keeps the agent's version.
- **The new test** puts an infinity in the last row, and runs on every chip.
- **Not a fault, but good to know:** with a causal mask, an infinity or NaN in a *hidden* row of V can turn earlier outputs of the same channel into NaN. The formula
  itself does that, because a hidden row has weight 0, and so does PyTorch. Here it only reaches rows in the same block. v0 on the CPU and the Intel GPU leaves hidden rows out, so it doesn't happen there.

## Next
- A chip with stronger matrix units. Guessing the maximum should help more where the matrix units are faster compared with
  the rest of the chip. That's a prediction, not a result.
- NVIDIA: keep Q in shared memory at D 128, to free registers for wider blocks.
- Intel GPU: look at the compiled code. The agents think the math itself is the limit now, but nobody has checked.
