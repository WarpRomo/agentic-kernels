# All results

The short version is in the [README](README.md).

## RTX 5060 Laptop

Microseconds per call, lower is better. Median of 30, on 154,880 tokens.

| Scores | Setting | Rows | Tokens kept | Ours | vLLM | Ours vs vLLM |
|---|---|---:|---:|---:|---:|---|
| Spread out | top-p 0.9 | 1 | 16,673 | 49 | 61 | **1.24x faster** |
| Spread out | top-p 0.9 | 8 | 16,673 | 78 | 98 | **1.26x faster** |
| Spread out | top-p 0.9 | 64 | 16,673 | 340 | 560 | **1.65x faster** |
| Spread out | top-p 0.9 | 256 | 16,673 | 1,282 | 2,213 | **1.73x faster** |
| Confident | top-p 0.95 | 1 | 3 | 31 | 32 | about the same |
| Confident | top-p 0.95 | 8 | 3 | 55 | 51 | 8% slower |
| Confident | top-p 0.95 | 64 | 3 | 278 | 268 | 4% slower |
| Confident | top-p 0.95 | 256 | 3 | 1,077 | 1,031 | 4% slower |
| Confident | top-k 20, top-p 0.95 | 1 | 3 | 31 | 29 | 7% slower |
| Confident | top-k 20, top-p 0.95 | 8 | 3 | 55 | 47 | 17% slower |
| Confident | top-k 20, top-p 0.95 | 64 | 3 | 280 | 262 | 7% slower |
| Confident | top-k 20, top-p 0.95 | 256 | 3 | 1,085 | 1,011 | 7% slower |
| Spread out | top-k 50 | 1 | 50 | 31 | 27 | 15% slower |
| Spread out | top-k 50 | 8 | 50 | 55 | 47 | 17% slower |
| Spread out | top-k 50 | 64 | 50 | 268 | 256 | 5% slower |
| Spread out | top-k 50 | 256 | 50 | 1,063 | 991 | 7% slower |

- **Noise:** the same kernel timed under two names differed by at most 2.4%.
- **With 248,320 tokens:** 1.2 to 1.6x faster with many tokens kept, 10 to 22% slower with few.
- **Against sorting the row in PyTorch:** 9 to 14x faster with 8 rows.
- **Why few tokens is hard to win:** vLLM's kernel then already runs close to the speed of the GPU's memory.

The scores are made up, not from a real model. "Spread out" is the pattern vLLM's own benchmark
uses. "Confident" puts 8 scores well above the rest.

Machine: RTX 5060 Laptop (8 GB), plugged in, also driving the display. WSL2, driver 617.71,
PyTorch 2.16.0+cu132, Triton 3.9.0, CUDA 13.2. Every timing, the versions and the exact commands
are in [results/](results/).
