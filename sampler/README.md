# Top-k / top-p on a GPU, written by an AI agent

When a language model picks its next token, it has a score for every token it knows, often
150,000 or more. **Top-k** keeps the k best. **Top-p** keeps the smallest group of best tokens whose
probabilities add up to p. This kernel does both, written and tuned by Claude Code and raced
against the one in vLLM, a widely used LLM server.

**Result on an RTX 5060 Laptop GPU:**
- **When top-p keeps many tokens** (about 17,000), ours is **1.2 to 1.7x faster**.
- **When few tokens are kept**, which is the usual case for a confident model, ours is **up to 18% slower**
  in most tests, and about the same for a single row.
- **When one token is forced** with a huge score, ours is 4 to 9x slower. See the limits below.

## The idea

Sorting 150,000 numbers is slow, and so is reading them more than once. So:

1. **Read once.** Drop every score into one of 2,048 buckets while reading, and add up the
   probability in each. That shows which few buckets hold the cutoff.
2. **Guess where the buckets start.** They depend on the largest score, which isn't known until the end.
   A sample of 1,024 scores gives a good enough guess.
3. **Blank the rest without looking.** The first pass notes the largest score in every group of
   512. If that's below the cutoff, the whole group is erased without being read again.
4. **Finish exactly.** Only the scores in the cutoff buckets are compared one by one.

The answer is exact, not approximate: ties go to the lowest token number. Also, a row gets the
same answer whatever else is in the batch, which vLLM's kernel
[doesn't promise](https://github.com/vllm-project/vllm/issues/71701).

## Results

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
are in `results/`.

## Limits

- **Slow path.** If one score is far above the sampled guess, or over 16,384 scores land in the cutoff
  buckets, the row goes through a slower exact search. With a forced token at 8 rows that took 426 µs
  against vLLM's 48. With all scores equal it was the other way round: 489 µs against 3,075.
- **One GPU.** v1 and v2 are CUDA only, tuned and timed on this laptop. v0 also compiles for AMD
  but has never run there.
- **One stream.** Two streams can't call it at the same time, because they'd share its workspace.
- **Small part of the total.** In one test by vLLM's developers on an AMD chip, this step was about 1.4%
  of the time per token.

## Try it

You need Linux or WSL2 and an NVIDIA GPU.

```
pip install triton numpy pytest "nvidia-cuda-nvcc==13.2.*" "nvidia-nvvm==13.2.*"
pip install torch --index-url https://download.pytorch.org/whl/cu132
python -m pytest
python -m bench.bench
```

## Files

| | |
|---|---|
| `kernels/topk_topp/v2_skip_reads.cu` | The best kernel |
| `kernels/topk_topp/v0_radix.hip` | The simplest one. Read this first |
| `LOG.md` | Every attempt, and what was learned |
| `baselines/vllm_triton/` | vLLM's kernel, unmodified |
| `agent_kernels/reference.py` | The exact answer in 64-bit floats |
| `tests/`, `bench/` | Correctness and timing |
| `docs/` | An earlier plan for AMD's MI300X |

Apache-2.0.
