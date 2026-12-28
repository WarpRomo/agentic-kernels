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
- Round 2, agent 1: Work in windows so step 2 finds K and Q in L2 → 0.852x
- Round 2, agent 3: Step 1: invert by 16x16 halves, skip the empty triangle, cheaper exponentials → 1.019x
- Round 2, agent 1: Prefetch V through shared memory; write out in full 32-byte pieces → 1.030x
- Round 2, agent 2: Cut slices into parts so every launch fills all SMs evenly → 0.978x
- Round 2, agent 1: Prefetch the chunk after next into L2 → 0.965x
- Round 2, agent 2: Alternate both steps on short windows that stay in L2 cache → 0.801x
- Round 2, agent 1: Also pack Fix and Mix and write them in full pieces → 1.023x
- Round 2, agent 3: One pass: two warps prepare the next chunk while eight stream this one → 0.719x
- Round 2, agent 2: Request V and Q early so no chunk waits for memory → 0.959x
- Round 2, agent 2: Step 1 reads Q into registers, so more blocks overlap per SM → 1.026x
- Round 2, agent 3: Three big products in scaled FP16 with 16-bit sums, twice the mma speed → 0.981x
- Round 2, agent 3: FP16 with 16-bit sums when few blocks per SM, else BF16 → 1.041x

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


## Lessons from round2-agent1

- **Kept, 1.030x (try 2):** V is copied to shared memory a chunk ahead, `out` is put in order there and written in full 32-byte pieces, and step 2 skips the empty quarter of Fix and Mix. 16 heads with one text gained most (1.12x); the other tests were 0.99x to 1.02x, close to noise. The three changes were not timed apart. A block now uses 33.5 KB, chosen so three should still fit per SM.
- **Didn't work, 0.852x (0.77x to 0.94x):** cutting the work into windows (about 8 MB of K and Q, at most 40 heads) so step 2 finds step 1's K and Q in L2. By count this saves up to 40% of GPU memory traffic, if the L2 is big enough (its size wasn't checked). Each extra window seems to cost 10 to 40 us, estimated from the totals: two more launches, blocks waiting for the slowest one, and S saved and loaded. Larger windows were not tried.
- **Didn't work, 0.965x:** `prefetch.global.L2` for the chunk after next, on top of try 2. 32 heads fell to 0.85x and 0.87x. Likely reason, not measured: the extra requests compete with the real ones. Prefetching only Q or V was not tried.
- **No clear gain, 1.023x:** also packing Fix and Mix in GPU memory and writing them from step 1 in 16-byte pieces. Level with try 2 within noise, so left out for simplicity.
- With 32 heads, none of these memory ideas helped. Time step 1 and step 2 separately, and count blocks per SM, before trying another one: 64 blocks on 26 SMs means some SMs get three and others two.


## Lessons from round2-agent2

- **Kept, 1.026x (0.996x to 1.066x by test; the parent had 1.013x, so the gain over it is about 1% and close to noise):** step 1 reads Q straight into registers as a left input, and four needless barriers around the decay sum are gone. Shared memory per block of step 1 falls from about 20.7 to 12.5 KB, so more blocks should fit per SM (not measured, and the two changes weren't timed apart). Step 1 may have more to give: its loads still overlap with nothing inside a block.
- **Filling the SMs evenly didn't help (0.978x).** Slices were cut in time so each launch of `stream` ran a multiple of 26 blocks. The old timings fit "time = blocks on the fullest SM" well, but that was a coincidence: one block per SM is far less than twice as fast as two. Don't plan around SM balance.
- **Alternating the two steps on short windows to reuse the L2 cache was much slower (0.801x; 0.71x with 4 texts).** Windows touched up to 12 MB, or 4 chunks at least, in groups of at most 39 heads. Each window cost a net 15 to 20 us with one text, probably from draining and restarting the chip. Larger windows weren't tried.
- **Requesting V and Q earlier in step 2 was slower (0.959x; 0.94x with 32 heads).** V came a chunk ahead in registers, Q's math moved later, at the price of a third barrier and more live registers. Which of these cost the time wasn't measured. Together with round 1, this is two failures for earlier loading in step 2.
- Still unknown: what limits step 2. Three guesses from total times were wrong here, so time the steps separately first, if the loop can allow it.


## Lessons from round2-agent3

- **Kept, 1.041x (try 4; this round began at 1.013x):** two versions of step 2, picked by blocks per SM. FP16 inputs with 16-bit sums below two blocks per SM, BF16 with 32-bit sums otherwise. 16 heads got 1.12x, 32 heads 1.04x to 1.06x; 4 texts (0.99x) and 16 texts (1.00x) gained nothing. The switch point is a guess between two measured points (32 and 64 blocks on 26 SMs).
- **FP16 sums everywhere: 0.981x.** 1.12x with 32 blocks, but 0.91x to 0.98x with 64 or more. Likely the extra scaling and converting costs more than the faster `mma` saves once SMs are full; not measured separately. Power-of-two scales per token (from step 1) and per column of S keep FP16 in range for any finite input, and accuracy passed, repeated keys too.
- **Less math in step 1 (try 1, kept): 1.019x, within noise of the 1.013x before.** Inverting by 16 x 16 halves in 32 bits, skipping the empty triangle and `ex2` for `exp`. It passes the accuracy tests, unlike 16 x 16 inverses with X rounded midway. So step 1's math is probably not what limits it.
- **One pass with 2 preparing warps next to 8 streaming warps in one block per head: 0.719x** (0.59x with 16 heads). It reads K and Q once and stores no Fix or Mix, yet lost everywhere. Third one-block or one-pass design to lose: don't try another without timing its parts.
- **Next:** nobody has timed step 1 and step 2 separately or read the clock and register counts; all explanations here are guesses from totals. Do that first. Then try cheaper BF16 to FP16 conversion for full SMs, and tune the switch point.

