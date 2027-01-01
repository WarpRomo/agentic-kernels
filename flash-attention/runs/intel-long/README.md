# One long run, from the plain kernel

Two agents, one after the other, without any of our other kernels or lessons. 10 tries and 40 quick timings each, about 2.7 million new tokens in all, counted from their logs. Claude Code's own number, 288,000, leaves out most of what is loaded again after waits.
The run was planned for 8 rounds and stopped after 2. Their journals: [round 1](journal-round-1.md), [round 2](journal-round-2.md). Scripts and
kernels that the journals name but that aren't in `attempts/` weren't kept.

11 attempts, 2 failed. Speeds are compared with the kernel the run started from, in quick timings.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="attempts-dark.svg">
  <img alt="Speed of every attempt" src="attempts-light.svg" width="600">
</picture>

| # | Round | Idea | Lessons used | Result |
|---:|---:|---|---|---|
| 1 | 1 | Blocked matrix product: many rows of Q per thread, transposed K |  | **[14.00x](attempts/01.cl), new best** |
| 2 | 1 | Block transpose in pack, one-instruction multiply-adds, long causal rows first |  | [wrong answers](attempts/02.cl) |
| 3 | 1 | Block loads, transpose and block stores in pack; long causal rows first |  | [wrong answers](attempts/03.cl) |
| 4 | 1 | Block transpose in pack fixed, one-instruction multiply-adds, long causal rows first |  | **[17.05x](attempts/04.cl), new best** |
| 5 | 1 | Six rows per thread instead of seven at 128 channels |  | **[18.21x](attempts/05.cl), new best** |
| 6 | 1 | Causal rows in their natural order again |  | **[18.87x](attempts/06.cl), new best** |
| 7 | 2 | Load 16 channels of 16 keys in one 512-byte load |  | [18.68x](attempts/07.cl) |
| 8 | 2 | Eight rows per thread, Q read again for every 16 keys | flash-attention/intel/2 | [18.78x](attempts/08.cl) |
| 9 | 2 | Seven rows, Q read again 32 channels at a time | flash-attention/intel/2 | [18.35x](attempts/09.cl) |
| 10 | 2 | Eight rows, Q read again 32 channels at a time | flash-attention/intel/2 | [18.84x](attempts/10.cl) |
| 11 | 2 | Causal: 8 rows with Q read again; no mask: 6 rows | flash-attention/intel/2 | **[19.19x](attempts/11.cl), new best** |

## What the agents learned

**flash-attention/intel/1** (do): Compute attention as a register-blocked matrix product: each thread keeps several rows of Q, their scores and their output sums in registers and walks once over K and V.
- Why: Every loaded and converted value of K and V is used once per row instead of once in total, and one pass replaces two. This gave most of the speed: 14x with the first version.
- How: Pack K so that one register holds one channel of 16 keys. For each block of 16 keys, multiply each packed channel by one broadcast channel of each Q row and add to that row's 16 scores. Turn scores into weights relative to a reference: the largest score of the first block. Scale the sums down only if a later weight would get huge. Then add each row of V times one broadcast weight to each row's sums. Unroll the inner loops. Check the spill report: compilers may hoist all broadcasts of Q out of the loop, one register each. An empty inline assembly statement that claims to change Q inside the loop stops that and was worth almost 3x here.
- Should hold when: Chips without a matrix unit but with many registers per thread. You notice it when the plain kernel is far below the chip's multiply-add rate. If spilled bytes equal rows x channels x register size, the broadcasts were hoisted.
- Measured: intel: helped (14.00x)
- Status: seen in one run only

**flash-attention/intel/2** (do): Tune the rows per thread by timing, also below the largest number that fits: the fastest kernel left many registers free.
- Why: At 128 channels 6 rows took 13.7 ms, 7 took 14.2 and 8 took over 18, even in a version that didn't spill. Nearly full registers slowed the code down. The cause wasn't seen; register bank conflicts are a guess.
- How: Make the number of rows a constant. Find the largest one that doesn't spill, then time that one and the next two or three below it at the same size. Take the fastest, not the largest. Do it again after each change that alters how many registers are in use. Reading Q again from memory to make room for more rows was slower here at every number of rows tried.
- Should hold when: Threads with a fixed set of registers and a compiler that assigns them. You notice it when one more row makes the kernel slower although the spill report says zero.
- Measured: intel: helped (1.22x), helped (1.05x), no effect (1.00x), no effect (0.97x), no effect (1.00x), no effect (1.02x)
- Status: seen in one run only
- The same tries also used flash-attention/intel/3, flash-attention/intel/4, flash-attention/intel/5, flash-attention/intel/6, flash-attention/intel/7, so the change may be due to those
- On intel it carried over. Without a mask and with Q in registers, 6 stayed best. Its note that reading Q again is slower at every number did not hold: with 8 rows it won on causal sizes.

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
- Measured: intel: helped (1.05x), helped (1.04x)
- Status: a warning from one run. Later tries that heed it don't test it
- The same tries also used flash-attention/intel/2, so the change may be due to those
- On intel it carried over. In one look at causal 512, reversing only the last heads was slower too: 2.16 ms against 2.01.

**flash-attention/intel/5** (do): Give each kind of input its own number of rows per thread, also when the caller fixes the number of groups: start enough groups for the smallest number and let spare ones leave at once.
- Why: Without a mask 6 rows were best at 512 and 1024, with a causal mask 8 rows were. One kernel with both reached 19.19x, against 18.87x and 18.84x for each alone. Spare groups cost nothing that could be seen.
- How: Time every candidate at all sizes, with and without the mask, and compare size by size, not only the total: a tie can hide opposite wins. Let the caller count groups for the smallest number of rows. In the build for the other kind of input, let each group take the larger number, counted from its own group number. A group whose first row is past the end returns before it loads anything. Make sure that the larger number is never below the one used for counting, or rows are left out. Choose between the two at compile time, so that neither loop pays for the other in registers.
- Should hold when: Starting an idle thread is cheap and the mask is known when compiling. Notice it when two versions tie in total but win at different sizes. Time an empty kernel first to see what idle groups cost.
- Measured: intel: no effect (1.00x), no effect (1.00x), no effect (1.02x)
- Status: seen in one run only
- The same tries also used flash-attention/intel/2, flash-attention/intel/6, flash-attention/intel/7, so the change may be due to those

**flash-attention/intel/6** (do): With a causal mask, use a number of rows per thread that divides the number of keys per block, such as 8 rows with blocks of 16 keys.
- Why: 8 rows took 1.93 and 6.64 ms at causal 512 and 1024, 7 rows took 2.12 and 7.31, though 7 was faster at 512 without a mask. The likely reason: a group that straddles two blocks does a whole block for a few rows. That wasn't measured alone.
- How: A thread walks over keys in blocks up to its last row. If its rows start and end in the same block, it does no extra block. List the numbers that divide the block size. Take the ones that fit the registers without spilling, then time them against the best number so far, on causal sizes. If the next divisor needs too many registers, free some first, for example by reading Q again for every block. Keep the old number for inputs without a mask, where this doesn't matter, unless timing says otherwise.
- Should hold when: Any chip that handles keys in blocks as wide as its vector. It counts most for short inputs, where one extra block is a larger share. Notice it when causal runs take clearly more than half of the time without a mask.
- Measured: intel: no effect (0.97x), no effect (1.00x)
- Status: seen in one run only
- The same tries also used flash-attention/intel/2, flash-attention/intel/5, flash-attention/intel/7, so the change may be due to those

**flash-attention/intel/7** (do): If registers limit the rows per thread, try to read Q again for every block of keys, with multiply-adds in whole-row assembly blocks and Q loaded 32 channels at a time.
- Why: It made room for 8 rows instead of 6 without spilling. In total it only tied (18.84x against 18.87x), but causal 1024 fell from 6.98 to 6.64 ms. At 512 without a mask it lost: 4.13 against 3.74 ms.
- How: Keep only scores and sums in registers. For every 16 keys, load Q again, 32 channels of each row per load, and widen 16 at a time. Make the address depend on the loop in a way that the compiler can't see through, or it moves the loads out of the loop and spills. Write the 64 multiply-adds of one V row group or eight key channels as one assembly statement on whole vectors. Avoid branches around the loads: one for a short last group spilled 1 KB in a look and took 22 ms. In looks with 7 rows at 512, loads of 16, 32 and 64 channels took 3.98, 3.83 and 3.88 ms.
- Should hold when: Threads whose registers are nearly full of Q and sums. With many registers to spare, keep Q. Notice it when one more row spills. Time short and long inputs, because longer threads seem to end less evenly.
- Measured: intel: no effect (1.00x), no effect (0.97x), no effect (1.00x)
- Status: seen in one run only
- The same tries also used flash-attention/intel/2, flash-attention/intel/5, flash-attention/intel/6, so the change may be due to those

**flash-attention/intel/8** (avoid): Don't spend tries on larger loads of K once every loaded value is used by several rows: joining two loads into one of 512 bytes gained nothing.
- Why: The try gave 18.68x against 18.87x. In a look, reading the same 32 keys over and over saved only about 1.0 of 13.5 ms, so cache misses are a small part.
- How: First measure the most that loads can give: make every step read the same small block, so that the number of loads stays and the misses go. If the time falls by less than a tenth, leave the loads alone. Prefetch, loads one step early and loads in pairs also lost in looks, in kernels whose answers weren't checked. Don't trust a gain below one percent in a single quick run: here a look showed 0.4% more speed and the full try showed 1% less.
- Should hold when: Chips with a cache near the compute units and several threads per unit that cover each other's waits. With few threads or slow memory the same-block test will show a larger gap, and then loads are worth work.
- Measured: intel: no effect (0.99x)
- Status: a warning from one run. Later tries that heed it don't test it

