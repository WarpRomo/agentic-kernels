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

## Intel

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
  more between CPU and GPU crashes Intel's driver. Copying in 8 MB pieces works.

## Next
- A chip with stronger matrix units. Guessing the maximum should help more where the matrix units are faster compared with
  the rest of the chip. That's a prediction, not a result.
- NVIDIA: keep Q in shared memory at D 128, to free registers for wider blocks.
- Intel: short sequences at D 128, where PyTorch is still up to 38% faster.


# Attempts in this run

- Round 1, agent 1: Reload Q for every tile, so more rows fit in registers → 1.181x
- Round 1, agent 3: Read K and V in 256-byte blocks instead of 32-byte ones → 1.373x
- Round 1, agent 1: Reload Q per tile at 128 channels, with 9 rows → 1.263x
- Round 1, agent 3: 256-byte reads, plus 6 rows of Q for 128 channels → 1.113x
- Round 1, agent 2: Read K and V 256 bytes per message; transpose K in blocks → failed
- Round 1, agent 1: Reload Q per tile at 128 channels, with 10 rows → 1.284x
- Round 1, agent 2: Read K and V 256 bytes per message; transpose K in blocks → 1.609x
- Round 1, agent 1: 10 rows, and read a whole row of V at once → 1.262x
- Round 1, agent 3: 256-byte reads; reread Q per tile to fit 8 rows → 1.276x
- Round 1, agent 2: Six rows per sub-group at 128 channels, now that reads are merged → 1.263x
- Round 1, agent 3: 256-byte reads; widen FP16 Q late to fit 6 rows → 1.363x
- Round 1, agent 2: Merged reads, block transpose, and widening Q 16 channels at once → 1.617x

## Lessons from round1-agent1

- At D 128, reading Q again for every tile instead of keeping it in registers allows more rows: 8 rows gave 1.18x, 9 gave 1.26x, 10 gave 1.28x (one run each, so 9 and 10 are close).
- Likely reason FP16 Q did nothing in v2: the compiler can move the FP32 conversion out of the loop. The row index adds `t >> 30` (always 0) to stop it moving the reads out too. Neither was checked in the compiled code.
- By a hand count, 10 rows needs about 225 of 256 registers during Q K^T, and 11 would need about 245 before temporaries. 11 was not tried.
- Reading a whole row of V (8 blocks) in one message didn't help on top of 10 rows: 1.26x against 1.28x, slower at 512 tokens and about 1% faster at 2,048 without a mask.
- D 64 is not timed by attempt.py. It still uses 7 rows with Q in registers, but its loop code changed slightly (Q is converted once per block), so time it before merging.


## Lessons from round1-agent2

- Two changes made together gave 1.61x at D 128 (1.41x at 2,048 tokens, 1.75x at 512): K and V read 256 bytes per message (`read_us8`) instead of 32, and `pack` turning whole blocks. They were never timed apart. The gain is largest on short inputs, which fits `pack` having been costly there.
- Block reads don't compile with sub-groups of 32. `pack` uses ordinary 4-byte loads there, with one working sub-group per 64x16 work-group; the rest stop at once. `reqd_work_group_size` works with the fixed launch.
- 6 rows at D 128 is still slower than 5 with the merged reads (1.26x against 1.61x). The cause wasn't checked; running out of registers is only a guess.
- Widening Q to FP32 16 channels at a time, instead of one number per multiply, made no real difference (1.617x against 1.609x), so the simpler version was kept.
- D 64 passed the tests, but the benchmark only timed D 128. Time D 64 before adopting this: it uses the same new reads and `pack`. Its row count (7) wasn't retuned.


## Lessons from round1-agent3

- **Read K and V 256 bytes per request (`block_read_us8`), not 32: 1.37x at D 128, 5 rows.** Best result, and the version left in `kernel.cl`. The same change also put unroll hints on every loop over registers; the two weren't timed apart. D 64 uses the new reads too, but the loop printed no D 64 timings, so check it.
- **6 rows at D 128 is still slow (1.11x) if you only change the row count.** Likely cause (not confirmed, no compiler output seen): the compiler widens all of Q to FP32 before the loop, so FP16 Q saves no registers.
- **Hiding that from the compiler fixes 6 rows, but only ties with 5 (1.36x).** Q was XORed with a value that is always 0 (`t >> 30`), then widened 16 channels at a time. More rows no longer buy much once the reads are big.
- **Reading Q again for every tile to fit 8 rows was slower (1.28x).** Causal was as good as the best, unmasked was worse. The many 32-byte reads of Q may be why; bigger ones weren't tried.
- **Not tried:** 512-byte reads (`us16`), 7 rows with the late widening, and a cheaper `pack` for short inputs.

