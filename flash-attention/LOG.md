# What was tried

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

## Next
- A different chip. Guessing the maximum should help more where the matrix units are faster compared with
  the rest of the chip. That's a prediction, not a result.
- Keep Q in shared memory at D 128, to free registers for wider blocks.
