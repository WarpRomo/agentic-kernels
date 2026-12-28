# What was tried

Microseconds on the RTX 5060 Laptop with 154,880 tokens and 8 rows, from
`results/rtx5060-laptop-versions.json` (10 repeats).

| | Idea | Confident, top-p .95 | Spread out, top-p .9 | Spread out, top-k 50 |
|---|---|---:|---:|---:|
| v0 | Narrow down the cutoff by counting, many reads | 1,216 | 4,466 | 89 |
| v1 | Read once into buckets | 86 | 113 | 80 |
| v2 | Skip reads in the second pass | **55** | **78** | **53** |
| vLLM | | 51 | 98 | 47 |

The vLLM row is from the main run in `results/rtx5060-laptop.json`. The notes below come from quick
tuning runs whose raw timings weren't saved.

## v1: read once
It was correct on all tests after one fix: in the last block of an odd-sized row, some threads left
the loop early while others still waited for them.

## A wrong guess about v1
Counting into buckets looked like the slow part. Switching it off saved only about 2 µs of 37.
Reading memory was the real cost, so v2 is about reading less.

## v2: skip reads
- Erasing whole groups without reading them helped most.
- It got two things wrong at first. It rebuilt the guessed maximum as `top - 40`, which isn't exactly the
  original in 32-bit math. And with scores near a billion, buckets lose their meaning, so
  those rows now take the slow path.
- Small lists of candidates are now ranked directly, which saves a few microseconds.

Working in groups that fit in the chip's cache matters when many tokens are kept: at 256 rows, groups of
20 MB took 1,284 µs and groups of 64 MB took 1,532.

## Next
- Handle a forced token without the slow path, for example by checking the true maximum before
  trusting the guess.
- One launch instead of two for small batches, where the gap to vLLM is largest.
- Real model scores instead of made-up ones.
- A second chip.
