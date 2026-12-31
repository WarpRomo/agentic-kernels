# Journal

**Best: try 6, 18.87x** (= kernel.cl = v10.cl). ms: 512 3.74, 1024 13.66, 2048 51.28, causal 512 2.02, causal 1024 6.98.
Blocked matrix product: M rows of Q per thread, K packed as [block of 16 keys, channel, 16], Q + scores + sums in registers.

Tries: 1 blocked product 14.0x. 2 and 3 wrong (pack, see below). 4 fixed 17.05x. 5 M=6 18.21x. 6 natural causal order 18.87x.
Used: 6 tries, 34 looks. The looks below are at 1024 x128 unless they say otherwise.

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
