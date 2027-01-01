# Flash Attention on a CPU

One agent, two of its four tries, one of its four questions to the proofs project, and about 1 million new tokens, counted from its log (Claude Code's own number, 115,000, leaves out most of what is loaded again after waits). It started from the plain CPU kernel and could read the Intel GPU's
kernel and its lessons. The run was planned for three rounds and stopped after one. Against PyTorch, the second try is [1.7x as fast](../../RESULTS.md#cpu). [The question it asked](questions/001.py)

2 attempts, 0 failed. Speeds are compared with the kernel the run started from, in quick timings.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="attempts-dark.svg">
  <img alt="Speed of every attempt" src="attempts-light.svg" width="600">
</picture>

| # | Round | Idea | Lessons used | Result |
|---:|---:|---|---|---|
| 1 | 1 | Register-blocked matrix products with packed K, V and a running softmax | flash-attention/intel/1, flash-attention/intel/2, flash-attention/intel/4 | **[19.68x](attempts/01.cpp), new best** |
| 2 | 1 | Pack heads just in time, track maxima in registers, fewer threads when short | flash-attention/intel/1, flash-attention/intel/2, flash-attention/intel/4 | **[19.63x](attempts/02.cpp), new best** |

## What the agents learned

**flash-attention/intel/1** (do): Compute attention as a register-blocked matrix product: each thread keeps several rows of Q, their scores and their output sums in registers and walks once over K and V.
- Why: Every loaded and converted value of K and V is used once per row instead of once in total, and one pass replaces two. This gave most of the speed: 14x with the first version.
- How: Pack K so that one register holds one channel of 16 keys. For each block of 16 keys, multiply each packed channel by one broadcast channel of each Q row and add to that row's 16 scores. Turn scores into weights relative to a reference: the largest score of the first block. Scale the sums down only if a later weight would get huge. Then add each row of V times one broadcast weight to each row's sums. Unroll the inner loops. Check the spill report: compilers may hoist all broadcasts of Q out of the loop, one register each. An empty inline assembly statement that claims to change Q inside the loop stops that and was worth almost 3x here.
- Should hold when: Chips without a matrix unit but with many registers per thread. You notice it when the plain kernel is far below the chip's multiply-add rate. If spilled bytes equal rows x channels x register size, the broadcasts were hoisted.
- Measured: intel: helped (14.00x); cpu: helped (19.68x), helped (1.04x)
- Status: held on another chip, cpu, in 2 of 2 later tries
- The same tries also used flash-attention/intel/2, flash-attention/intel/4, flash-attention/cpu/1, flash-attention/cpu/2, flash-attention/cpu/3, flash-attention/cpu/4, so the change may be due to those
- On cpu it carried over. The same idea gave 19.7x at once. With 16 registers it needs small tiles and blocks of keys that fit the cache, not one walk over K and V per few rows.

**flash-attention/intel/2** (do): Tune the rows per thread by timing, also below the largest number that fits: the fastest kernel left many registers free.
- Why: At 128 channels 6 rows took 13.7 ms, 7 took 14.2 and 8 took over 18, even in a version that didn't spill. Nearly full registers slowed the code down. The cause wasn't seen; register bank conflicts are a guess.
- How: Make the number of rows a constant. Find the largest one that doesn't spill, then time that one and the next two or three below it at the same size. Take the fastest, not the largest. Do it again after each change that alters how many registers are in use. Reading Q again from memory to make room for more rows was slower here at every number of rows tried.
- Should hold when: Threads with a fixed set of registers and a compiler that assigns them. You notice it when one more row makes the kernel slower although the spill report says zero.
- Measured: intel: helped (1.22x), helped (1.05x), no effect (1.00x), no effect (0.97x), no effect (1.00x), no effect (1.02x); cpu: helped (19.68x), helped (1.04x)
- Status: held on another chip, cpu, in 2 of 2 later tries
- The same tries also used flash-attention/intel/1, flash-attention/intel/3, flash-attention/intel/4, flash-attention/intel/6, flash-attention/intel/7, flash-attention/intel/5, flash-attention/cpu/1, flash-attention/cpu/2, flash-attention/cpu/3, flash-attention/cpu/4, so the change may be due to those
- On intel it carried over. Without a mask and with Q in registers, 6 stayed best. Its note that reading Q again is slower at every number did not hold: with 8 rows it won on causal sizes.
- On cpu it carried over. Timed 4, 5 and 6 rows at 2048 x 128 in a look: 49.7, 47.3 and 46.2 ms. The advice to time it held, but here the largest number that fits was best.

**flash-attention/intel/3** (do): If the number of work-items for packing is fixed, let a few sub-groups do all the work with block loads, an in-register transpose and block stores, and let the rest leave at once.
- Why: Starting idle threads was almost free (0.05 ms for both kernels empty), while scattered access was slow. Packing fell from about 1.0 to 0.24 ms of a 4 to 5 ms run. It counts most for short inputs.
- How: Time the kernel with the main step switched off, then with packing empty too: this separates memory cost from thread cost. Give the group a fixed size that covers 16 keys. In one sub-group per 16 keys, load the 16 rows with block loads. Transpose each 16 x 16 square in four rounds: swap off-diagonal halves at distance 8, 4, 2 and 1 with sub-group shuffles. Write whole registers with block stores. Compute both shuffles before choosing per lane between them: shuffles inside a per-lane choice gave wrong answers in two tries.
- Should hold when: Chips with block loads and stores and cheap thread starts. You notice it when time grows with length as well as with length squared, and an empty packing kernel takes almost no time.
- Measured: intel: wrong answers, wrong answers, helped (1.22x)
- Status: seen in one run only
- The same tries also used flash-attention/intel/2, so the change may be due to those
- On intel it carried over. Already in the kernel. In looks with attention off, spreading the packing over 8 times as many sub-groups took 0.70 ms against 0.45. Letting spare groups leave also helped in the main step.

**flash-attention/intel/4** (avoid): Don't start the longest causal rows first to even out the end of the run: the natural order was faster.
- Why: Reversing the groups was meant to let short rows fill the gaps at the end. Causal runs took 2.19 ms reversed and 2.02 natural at length 512, and 7.89 against 6.98 at 1024. The reason wasn't measured.
- How: Keep group number and row number in the same order. If you want to try another order, change nothing else and time a causal size both ways. Here the reversal went in together with two other changes and the total still got better, which hid the loss until it was timed alone two tries later.
- Should hold when: Many heads, with groups handed out head by head, so that long and short rows mix anyway. With one or two heads it may differ: time both.
- Measured: intel: helped (1.05x), helped (1.04x); cpu: helped (19.68x), helped (1.04x)
- Status: a warning from one run. Later tries that heed it don't test it
- The same tries also used flash-attention/intel/1, flash-attention/intel/2, flash-attention/cpu/1, flash-attention/cpu/2, flash-attention/cpu/3, flash-attention/cpu/4, so the change may be due to those
- On intel it carried over. In one look at causal 512, reversing only the last heads was slower too: 2.16 ms against 2.01.

**flash-attention/intel/6** (do): With a causal mask, use a number of rows per thread that divides the number of keys per block, such as 8 rows with blocks of 16 keys.
- Why: 8 rows took 1.93 and 6.64 ms at causal 512 and 1024, 7 rows took 2.12 and 7.31, though 7 was faster at 512 without a mask. The likely reason: a group that straddles two blocks does a whole block for a few rows. That wasn't measured alone.
- How: A thread walks over keys in blocks up to its last row. If its rows start and end in the same block, it does no extra block. List the numbers that divide the block size. Take the ones that fit the registers without spilling, then time them against the best number so far, on causal sizes. If the next divisor needs too many registers, free some first, for example by reading Q again for every block. Keep the old number for inputs without a mask, where this doesn't matter, unless timing says otherwise.
- Should hold when: Any chip that handles keys in blocks as wide as its vector. It counts most for short inputs, where one extra block is a larger share. Notice it when causal runs take clearly more than half of the time without a mask.
- Measured: intel: no effect (0.97x), no effect (1.00x)
- Status: seen in one run only
- The same tries also used flash-attention/intel/2, flash-attention/intel/7, flash-attention/intel/5, so the change may be due to those

**flash-attention/intel/7** (do): If registers limit the rows per thread, try to read Q again for every block of keys, with multiply-adds in whole-row assembly blocks and Q loaded 32 channels at a time.
- Why: It made room for 8 rows instead of 6 without spilling. In total it only tied (18.84x against 18.87x), but causal 1024 fell from 6.98 to 6.64 ms. At 512 without a mask it lost: 4.13 against 3.74 ms.
- How: Keep only scores and sums in registers. For every 16 keys, load Q again, 32 channels of each row per load, and widen 16 at a time. Make the address depend on the loop in a way that the compiler can't see through, or it moves the loads out of the loop and spills. Write the 64 multiply-adds of one V row group or eight key channels as one assembly statement on whole vectors. Avoid branches around the loads: one for a short last group spilled 1 KB in a look and took 22 ms. In looks with 7 rows at 512, loads of 16, 32 and 64 channels took 3.98, 3.83 and 3.88 ms.
- Should hold when: Threads whose registers are nearly full of Q and sums. With many registers to spare, keep Q. Notice it when one more row spills. Time short and long inputs, because longer threads seem to end less evenly.
- Measured: intel: no effect (1.00x), no effect (0.97x), no effect (1.00x)
- Status: seen in one run only
- The same tries also used flash-attention/intel/2, flash-attention/intel/6, flash-attention/intel/5, so the change may be due to those

**flash-attention/intel/5** (do): Give each kind of input its own number of rows per thread, also when the caller fixes the number of groups: start enough groups for the smallest number and let spare ones leave at once.
- Why: Without a mask 6 rows were best at 512 and 1024, with a causal mask 8 rows were. One kernel with both reached 19.19x, against 18.87x and 18.84x for each alone. Spare groups cost nothing that could be seen.
- How: Time every candidate at all sizes, with and without the mask, and compare size by size, not only the total: a tie can hide opposite wins. Let the caller count groups for the smallest number of rows. In the build for the other kind of input, let each group take the larger number, counted from its own group number. A group whose first row is past the end returns before it loads anything. Make sure that the larger number is never below the one used for counting, or rows are left out. Choose between the two at compile time, so that neither loop pays for the other in registers.
- Should hold when: Starting an idle thread is cheap and the mask is known when compiling. Notice it when two versions tie in total but win at different sizes. Time an empty kernel first to see what idle groups cost.
- Measured: intel: no effect (1.00x), no effect (1.00x), no effect (1.02x)
- Status: seen in one run only
- The same tries also used flash-attention/intel/2, flash-attention/intel/6, flash-attention/intel/7, so the change may be due to those

**flash-attention/intel/8** (avoid): Don't spend tries on larger loads of K once every loaded value is used by several rows: joining two loads into one of 512 bytes gained nothing.
- Why: The try gave 18.68x against 18.87x. In a look, reading the same 32 keys over and over saved only about 1.0 of 13.5 ms, so cache misses are a small part.
- How: First measure the most that loads can give: make every step read the same small block, so that the number of loads stays and the misses go. If the time falls by less than a tenth, leave the loads alone. Prefetch, loads one step early and loads in pairs also lost in looks, in kernels whose answers weren't checked. Don't trust a gain below one percent in a single quick run: here a look showed 0.4% more speed and the full try showed 1% less.
- Should hold when: Chips with a cache near the compute units and several threads per unit that cover each other's waits. With few threads or slow memory the same-block test will show a larger gap, and then loads are worth work.
- Measured: intel: no effect (0.99x)
- Status: a warning from one run. Later tries that heed it don't test it

**flash-attention/cpu/1** (do): On a CPU, compute attention as two register-blocked matrix products over blocks of keys, with K and V repacked as 32-bit floats and a softmax that keeps a running maximum.
- Why: It gave 19.7x in one try. The fast cores ran at about 90% of their measured multiply-add peak, at 128 channels and length 2048. Each loaded value is used by several rows, and each block stays in a near cache.
- How: Pack K in panels of 16 keys, one channel after the other, and V in panels of 16 channels, one key after the other. Give a thread up to 96 rows of Q. For each 256 keys: score 6 rows against 16 keys at a time, so 12 registers hold scores. Find each row's largest score. If it beats the row's largest so far, scale that row's sums down. Turn scores into weights with a polynomial. Then add weights times V, 6 rows and 16 channels at a time. Store scores in the same 6 by 16 tiles that the second product reads. Keep weights above a tiny floor, to avoid slow subnormals. With a causal mask, let each row add its last few keys alone, because zero times infinity is NaN.
- Should hold when: Cores with about 16 vector registers and no matrix unit. Notice it when the plain kernel is far below the multiply-add peak. With 32 registers use larger tiles. Here 5 rows, 128 or 512 keys and 48 rows per step were all within about 3% of this.
- Measured: cpu: helped (19.68x)
- Status: seen in one run only
- The same tries also used flash-attention/intel/1, flash-attention/intel/2, flash-attention/intel/4, flash-attention/cpu/4, so the change may be due to those

**flash-attention/cpu/2** (do): Pack only a few heads at a time into reused slots, a few heads ahead of the rows that need them, instead of packing all heads first.
- Why: With 32 heads of 2048 x 128, all packed values take 64 MB, more than the L3 cache. Packing fell from about 6% to 1% of the threads' time. Side by side, the whole new version took 46.2 ms against 48.8. It also finds maxima in the score loop.
- How: Write one list of steps before the threads start: pack a part of a head, or compute some rows of a head. Put the packing of a head before the rows of a head that comes several places earlier. Let threads take steps from the list with one shared counter. Use enough slots for about 12 MB, but at least four. Keep two counters per head: keys packed and rows done. A row step waits until its head is packed. A packing step waits until the last user of its slot has all rows done. Each step waits only for steps earlier in the list, so there is no deadlock. Make the last row steps small, so that all threads end together.
- Should hold when: Many heads whose packed form is larger than the last shared cache. Notice it when packing takes several percent of a long run, though it's a tiny part of the work. Slots for 6 MB were slower than 12 in most timings, and 20 MB was no better.
- Measured: cpu: helped (1.04x)
- Status: seen in one run only
- The same tries also used flash-attention/intel/1, flash-attention/intel/2, flash-attention/intel/4, flash-attention/cpu/3, so the change may be due to those

**flash-attention/cpu/3** (do): For runs of a few milliseconds on a busy computer, leave about a tenth of the cores free: one late thread delays the whole parallel region.
- Why: At 512 x 64, clean calls took 2.6 ms with 20 threads and 2.75 with 18. But most calls with 20 had a thread that started 1 to 6 ms late, and took 3 to 14 ms. In the full try the gain at this size didn't show: 3.10 ms against 2.88 before.
- How: Log for each call when every thread starts and ends its work, in the benchmark's own calls. If the threads end together but one starts late, or the region waits for it at the start, the core was busy with something else. Estimate the work from the sizes. Below a limit of about five milliseconds, ask for a tenth fewer threads. Above it, use all. Compare medians of many calls, as the fastest call always favours all threads. Don't switch the number of threads from call to call while timing: the runtime then rebuilds its team, and the next call is slow.
- Should hold when: Shared or virtual machines and short runs. On a quiet machine with its own cores it costs about 5%. Notice it when the median is far above the fastest call. At 1024 x 128 and above, 18 threads were slower in the median.
- Measured: cpu: helped (1.04x)
- Status: seen in one run only
- The same tries also used flash-attention/intel/1, flash-attention/intel/2, flash-attention/intel/4, flash-attention/cpu/2, so the change may be due to those

**flash-attention/cpu/4** (avoid): Don't expect the small cores to reach their register-only multiply-add rate: there, every broadcast from memory takes time from the multiply-adds.
- Why: With 12 multiply-adds per step, a small core did 2.9 per clock tick without loads, 2.5 with 4 broadcasts, 2.1 with 8 and 1.8 with 12. Four plain loads were free, 12 cost as much as 9 broadcasts. Fast cores lost little.
- How: Time the inner loop shapes alone, pinned to each core, on all cores at once, and take medians. Add broadcasts and plain loads one kind at a time. Look at fast and small cores separately: without pinning, threads move to fast cores and hide the problem. Then weigh both kinds. Here shapes of 4 rows by 3 registers and 3 by 4 reached 2.1 on small cores, 5 by 2 reached 2.0, and the wider ones were slower on fast cores. So 6 by 2 stayed. Let threads take work as they get free, since a fast core did almost twice the rows of a small one.
- Should hold when: Chips that mix core types, or split 256-bit work in halves. Measured in looks only, no try tested another shape. The timing of 6 by 2 on small cores was unreliable. Notice it when one core type is much further below its peak.
- Measured: cpu: helped (19.68x)
- Status: a warning from one run. Later tries that heed it don't test it
- The same tries also used flash-attention/intel/1, flash-attention/intel/2, flash-attention/intel/4, flash-attention/cpu/1, so the change may be due to those

