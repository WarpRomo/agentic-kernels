# Journal

**Best: try 11, 19.19x** (= kernel.cl = both.cl). ms: 512 3.77, 1024 13.65, 2048 51.48, causal 512 1.93, causal 1024 6.65.
Without a mask it is try 6 (6 rows, Q in registers). Causal at 128 channels: 8 rows, Q read again.
Blocked matrix product: M rows of Q per thread, K packed as [block of 16 keys, channel, 16], Q + scores + sums in registers.

Tries: 1 blocked product 14.0x. 2 and 3 wrong (pack, see below). 4 fixed 17.05x. 5 M=6 18.21x. 6 natural causal order 18.87x. 7 K in one 512-byte load: right, 18.68x, not better.
8 to 10 Q read again (18.78, 18.35, 18.84x). 11 both loops, one per mask: 19.19x.
Used before round 2: 6 tries, 34 looks. Round 2: 5 tries, 34 looks. The looks below are at 1024 x128 unless they say otherwise.

## Measured
- Broadcasts of Q get hoisted out of the key loop, one register each: 28 KB spill, 46.8 ms. Empty asm volatile with +rw on q: 16.6 ms.
- pack (at 512): one element per work-item ~1.2 ms (estimate), scattered loads in SIMD16 1.02, in SIMD32 0.78, one sub-group with block
  loads + transpose + block stores 0.24 (that look had the shuffle bug; same amount of work). Both kernels empty: 0.05. Threads are free, scattered access isn't.
- SIMD32 has no block writes (compile error).
- Shuffles inside a per-lane ?: gave wrong answers (tries 2, 3). Do them before the ?:.
- mad as inline vISA with a scalar region: 14.21 against 14.84 built-in, and no spill at 64:10. Same answers (tries 2 and 3 had the same error to the last digit).
  With the sum as a separate input instead of +rw: 10 KB spill, but that kernel also held self-checks.
- Mixed-mode mad (half K/V operand): 23.3, far slower.
- M at 128, Q in registers: 5 14.18, 6 13.67, 7 14.1-14.2, 8 18.4 (spills 0.9 KB). M=8 squeezed so it doesn't spill: still 19.5.
- Q reloaded per key block: M=8 14.43, M=10 14.96, M=11 14.78 (spills).
- No gain: swapped mad factors, addresses once per block + native_exp2, loads one step early, one weight total per row, V half row by row.
- Causal 512: groups in reverse order 2.19, natural 2.02.
- Without the V half: 7.41 of 14.21, so both halves cost the same. No K/V loads: 12.97. Also no K/V conversions: 11.89.
- Calibration: 256 threads x 2.56M mads 15.9 ms, 512 threads 27.3 (which also shows > 16 heads). The step is ~910 G mads/s.

## Suspected, not shown
- 32 heads. Then the bare mads are ~9 of 13.7 ms; the rest is conversions, loads, pack and an uneven end.
- Why full registers slow the mads before anything spills: register bank conflicts? Nobody has seen the machine code.

## Not tried
- M at 64 channels: looks only time 128, so 64:10 is a guess by equal register use. 64:12 and 64:13 don't spill.
- Two key blocks per conversion of Q.
- Looks don't check answers. Self-checks that burn time when they fail work (selfcheck.cl).

## Round 2, looks at 1024 x128 (from try 6, 13.66-13.68)
- K/V widened with two integer instructions (shift, and; exact factor 2^-112): 14.18, slower. Kept in intconv.cl.
- Q converted by an asm volatile mov instead of the empty asm: 14.68, slower.
- K in 256-byte block loads: 13.63, no gain.
- Attention switched off, so pack alone: 0.45 (clean repeat; the computer was busier, the best took 14.74 in that look).
- Pack with each of the D/16 groups doing 16 channels, attention off: 0.70, slower than 0.45.
- Never change kernel.cl while a look runs: it reads the file late. One look here timed the wrong kernel that way.
- Two blocks of keys per conversion of Q (two.cl), M=6: 14.31, slower. No spill. Again: more live registers, slower.
- Whole vectors and one assembly block per group of multiply-adds (blk6.cl, made by blk.py), M=6: 13.99. Answers not checked.
- The same with M=8: 18.02, spills 1.1 KB. So whole vectors and assembly blocks don't cure the slowdown at 8 rows.
- blk with M=12 and no V half (khalf.py): 6.65 with pack. Mads alone would be ~4.9, pack 0.45. Two passes (scores first, weights kept in memory, then V), each with 12 rows,
  could thus reach ~12.8 at best before the extra memory traffic. Not worth it.
- blk + integer widening of K and V, eight registers at a time (blkint.py), M=6: 13.49. Helps here (13.99 before), though it hurt in the try 6 layout.
- blkint + every load one step early (early.py), M=6: 13.79, slower than 13.49, and 64:10 spills 0.4 KB.
- blkint, M=7: 14.87. 6 is still best.
- blkint (13.49) reading the same 32 keys over and over: 12.48. So cache misses cost ~1.0; the rest is computing and issuing loads.
- blkint + prefetch of the next 16 keys and values through the compiler's own lsc prefetch, M=6 (pre.py): 14.91, slower. The subgroup prefetch extension isn't in this driver.
- hyb.py, blkint K half + V half in try 6's order: 14.49. So V wants whole rows (one row of Q at a time, all channels), K doesn't seem to.
- mix.py, K half exactly as in try 6 + V as integer-widened assembly rows: 13.85. blkint6.cl (13.49) stays the best candidate.
- blkint with Q converted by one asm mov per register (blkq.py): 13.61, no gain over 13.49.
- blkint, M=8, Q read again for every 16 keys with one small load per row and 16 channels (rel.py): 13.69, no spill. Idea next: keep Q rearranged
  in the group's own rows of `out` until the results go there, so one 256-byte load brings 16 channels of 8 rows.
- own.py (Q rearranged in the group's rows of `out`, M=8): 21.9-22.1, but it spills 1.1 KB, with and without the t >> 30 that stops hoisting. Looking at the branch for a short last group as the cause.
- own.py without that branch (own8nobranch.cl, wrong if the rows don't divide by 8): 13.88, no spill. So the branch caused the spill, and one big
  load of Q instead of 64 small ones gains nothing over rel.py. Mads seem slower with more sums even without spills.
- rot.py, blkint M=6 with V's register pairs rotated by one against the sums: 14.06 against 13.49. Same instructions, so placement of registers
  matters (bank conflicts likely). Next: the same rotation on rel.py M=8.
- The same rotation on rel.py M=8: 14.32 against 13.69. Also 0.6 worse: keep register pair p of V with pair p of the sums.
- pair.py on rel.py M=8, both loads of K and two rows of V asked for together: 13.88 against 13.69. Waiting for loads isn't what's left.
- PROBLEM with every integer-widening kernel (intconv, blkint, rel, ...): an infinity or NaN in K or V becomes a finite 65536 or more, so the
  answer is wrong where try 6 gives NaN or infinity. Needs a check and a fallback before it can be a try. guard.py times the check alone.
- guard.py: 15.17 against 13.49. Noticing infinities costs far more than integer widening saves, so integer widening is dead. blkint6.cl and everything
  built on it (rel, own, rot, pair) must not be tried as they are: wrong for infinities and NaNs in K and V.
- skip.py, try 6 skipping the second 8 rows of V when no row may see them, causal 512: 2.03 against 2.02. No gain.
- pack2.py, pack with 512-byte loads and stores, attention off: 0.47 against 0.45. Packing is limited by memory, not by messages.
- Try 7, K in 512-byte loads, all sizes, median of 3 starts: 18.68x. The 13.63 in its look was noise: differences under ~1% in a look mean nothing.

### Where round 2 leaves it
- Of 13.66 ms: mads ~9.4 (estimate), pack 0.45, cache misses ~1.0, conversions of K/V/Q ~2 (estimate), rest unexplained.
- Without a mask nothing beat try 6 with right answers. The only faster look (13.49) is wrong for infinities and NaNs.
- Not tried: M at 64 channels is still a guess; a check for infinities without a chain of dependent max instructions (8 separate registers).
  It could win at most the 1.3% that integer widening gives. native machine code still not seen.
- Speculation: small changes of order or register placement move the time by 0.5 ms either way, so compare variants only by timing.
- Try 8 (relf.py M8 = relf8.cl: block layout, ordinary conversions so right for infinities too, 8 rows, Q read again for every 16 keys): right, 18.78x.
  ms: 512 4.13, 1024 13.88, 2048 50.94, causal 512 1.94, causal 1024 6.68. Better than try 6 at 2048 and both causal sizes, worse at 512.
  Fits time = 11.6 n^2 + 2.3 n (n = length / 1024), try 6: 12.0 n^2 + 1.7 n. Guess: longer threads leave a longer uneven end. Next: 7 rows.
- relf.py M7 (relf7.cl), at 512: 3.98, against 4.13 with 8 rows and 3.79 for try 6.
- relf2.py M7 (relf2_7.cl), Q loaded 32 channels at a time, at 512: 3.83. Address sums and small loads do cost something (3.98 before).
- relf4.py M7, Q loaded 64 channels at a time, at 512: 3.88. 32 at a time is better.
- Try 9 (relf2_7.cl): right, 18.35x. ms: 512 3.83, 1024 13.80, 2048 52.26, causal 512 2.12, causal 1024 7.31. Causal is much worse than with 8 rows
  (1.94, 6.68). Likely because 8 divides 16, so no group straddles two blocks of keys. Next: relf2 with 8 rows.
- relf2.py M8, at 512: 4.14, no better than relf8 (4.13). Loads aren't why 8 rows is slow at 512.
- tail.py on try 6, longest rows first only in the last heads (about 512 groups), causal 512: 2.16 against 2.01. Slower, like reversing all heads. So groups
  probably don't start in the order row, then head. Leave the order alone.
- Try 10 (relf2_8.cl): right, 18.84x. ms: 512 4.13, 1024 13.84, 2048 51.14, causal 512 1.93, causal 1024 6.64. Next: try 6's loop without a mask, this one with it:
  start groups for 6 rows, take 8 per group when causal, and let the spare groups leave at once.
- Try 11 (both.py, both.cl): right, 19.19x, the new best.
- Would try next: other row counts per mask or length, now that spare groups can leave (the harness only fixes the largest number of groups);
  16 rows causal at 64 channels, where 10 doesn't divide 16; why a run with 8 rows ends so late at 512.
