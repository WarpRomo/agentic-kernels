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

## Next

- Step 1 reads Q only to compute Mix. Doing that in step 2 would save memory traffic but add math.
- Texts of different lengths in one batch.
- A second chip.


# Attempts in this run

- Round 1, agent 3: Keep S, R and X in registers by working on their transposes → 1.013x
- Round 1, agent 1: Keep the state in registers on its side; load K and Q once → failed
- Round 1, agent 2: Rotate four shared memory pages so three blocks fit per SM → 0.996x
- Round 1, agent 1: Keep the state in registers on its side; load K and Q once → 0.872x
- Round 1, agent 2: Four rotating pages plus a register cap: three blocks per SM → 0.959x
- Round 1, agent 3: One pass: link tokens inside the stream, state in registers, two 16x16 inverses → failed
- Round 1, agent 3: One pass: link tokens inside the stream, state in registers, two 16x16 inverses → failed
- Round 1, agent 3: One pass: link tokens inside the stream, state stays in registers → 0.779x
- Round 1, agent 1: State in registers, one block per head, and Q read only once → failed
- Round 1, agent 2: Step 1 skips Q; step 2 builds the Q-K products itself → failed
- Round 1, agent 1: State in registers, one block per head, and Q read only once → 0.972x
- Round 1, agent 2: Step 1 skips Q; step 2 makes Mix between its own barriers → 0.951x

## Lessons from round1-agent1

- No overall gain, so `kernel.cu` is the unchanged starting kernel. Tries 2 and 4 passed at 0.87x and 0.97x; try 1 was a loading bug, try 3 failed on accuracy.
- Tried: do everything on its side (S^T, R^T, X^T). A result then has the thread layout of the next left operand, so S, R and X stay in registers, and one 256-thread block does a whole head and loads K and Q once. It works, but 32 heads became slower (0.78x to 0.82x). Likely cause, not measured: half as many blocks spread badly over 26 SMs.
- Not storing Mix (step 1 reads only K, step 2 makes G = d * QK^T and adds G X) came with fetching V through shared memory. Together they moved the sideways kernel from 0.87x to 0.97x: 1.09x with 4 texts of 32 heads, 1.03x with 16 heads. Not tried on the 2-slice kernel.
- G X loses accuracy when a key repeats, because the columns of X cancel (error 0.0073, limit 0.006). Adding a second small product with what rounding X to BF16 dropped fixes it.
- By count, the sideways kernel with G moves about 40% less GPU memory than the start, yet is no faster overall. So traffic is not the main limit; look at how blocks fill the SMs and at waiting inside a chunk. Untested idea: 2 slices of 4 warps with the sideways layout.


## Lessons from round1-agent2

- Nothing beat the starting kernel, so `kernel.cu` is that one, unchanged. My versions got 0.996x, 0.959x, a failed test and 0.951x.
- **Loading earlier didn't help (0.996x).** K, Q and the two halves of S shared four 8 KB pages that swap roles. The next Q loaded much earlier, one barrier went away and shared memory fell from 47 to 32 KB. Gains and losses were all within 3%.
- **Three blocks per SM was slower (0.959x).** Shared memory isn't the only limit: step 2 uses about 127 registers per thread, which allows two blocks. `__launch_bounds__(256, 3)` cut that to 80 but spilled 44 bytes per thread. Whether the spills or the third block cost the time wasn't measured.
- **Not reading Q in step 1 was slower (0.951x; 0.91x with one text of 4,096).** Step 2 made Mix instead, on top of the page scheme. Both slices of a head repeat that math, inside the part that must go in order. This saves traffic, but it doesn't pay in this form.
- **Don't round Fix R to 16 bits and then multiply by G.** It saves math, but the repeated-key test fails (error 0.0073, limit 0.006). Multiply G by Fix first. Time the two steps separately before the next idea: I guessed the bottleneck from totals and guessed wrong.


## Lessons from round1-agent3

- **Kept, 1.013x (0.985x to 1.045x by test, so close to noise):** step 2 works on S^T, R^T and X^T. Each result is already laid out as the next multiply's left input, so S, R and X never go through shared memory, and warps don't exchange data. Blocks shrink to 4 warps and about 30 KB. Shared-memory copies of S were therefore not the main cost.
- **Didn't work, 0.779x (0.69x to 0.88x):** dropping step 1 and making Fix and Mix inside `stream`. It reads K and Q once and stores nothing in between, but was slower in every test. Likely reason, not measured: each chunk now waits for the products and the 32-step inversion, and both slices of a head repeat them. Keep that work in the parallel step 1.
- **Failed accuracy:** solving X in two halves with 16 x 16 inverses instead of a full Fix. `test_repeated_key` gave 0.0067 against a limit of 0.006; the 22 tests before it passed. Likely reason: X is rounded to BF16 midway and a repeated key adds the errors up. It never got timed. Building the full Fix from 16 x 16 blocks in 32 bits, in step 1, is untested.
- **Not tried:** 128-column slices (8 warps) on top of the kept version, which now fit in shared memory and would load K and Q once per head; 32-column slices for few heads; skipping the empty upper triangle in step 1.
- **A try was lost to a compile error:** `st.shared.u16` needs an "h" constraint for a `uint16_t`, not "r".

