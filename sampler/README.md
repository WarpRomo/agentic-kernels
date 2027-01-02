# Top-k / top-p on a GPU, written by an AI agent

When a language model picks its next token, this step throws out the unlikely ones. Compared with the
kernel in vLLM, a widely used LLM server, ours is 1.2 to 1.7x faster when many tokens stay in the running,
and usually a little slower when few do.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/chart-dark.svg">
  <img alt="Speed compared with vLLM" src="results/chart-light.svg" width="600">
</picture>

| Case | Ours vs vLLM |
|---|---|
| Many tokens kept (about 17,000) | **1.2 to 1.7x faster** |
| Few tokens kept (3 to 50), the usual case for a confident model | From about the same to 18% slower |
| One token forced with a huge score | 4 to 9x slower |

## The idea

A model gives a score to every token it knows, often 150,000 or more. **Top-k** keeps the k best. **Top-p**
keeps the smallest group of best tokens whose probabilities add up to p. Both come down to one question:
*where's the cutoff?*

```
 best scores                                      worst scores
┌─────┬─────┬─────┬─────┬─────┬─────┬─────┬─────┐
│  2  │  9  │ 31  │ 80  │ 412 │ ... │     │     │   how many tokens landed in each bucket
└─────┴─────┴─────┴─────┴─────┴─────┴─────┴─────┘
 keep   keep   ↑ the cutoff is in here,   erase everything after
                 so only sort this one
```

Sorting 150,000 numbers is slow, and so is reading them more than once. So:

1. **Read once.** Drop every score into one of 2,048 buckets while reading, and add up the
   probability in each. That shows which few buckets hold the cutoff.
2. **Guess where the buckets start.** They depend on the largest score, which isn't known until the end.
   A sample of 1,024 scores gives a good enough guess.
3. **Blank the rest without looking.** The first pass notes the largest score in every group of
   512. If that's below the cutoff, the whole group is erased without being read again.
4. **Finish exactly.** Only the scores in the cutoff buckets are compared one by one.

The answer is exact, not approximate: ties go to the lowest token number. Also, a row gets the
same answer whatever else is in the batch. With vLLM's kernel, a near-tie can come out differently with another
batch size ([an open issue](https://github.com/vllm-project/vllm/issues/71701)).

## Try it

You need Linux or WSL2 and an NVIDIA GPU.

```
pip install triton numpy pytest "nvidia-cuda-nvcc==13.2.*" "nvidia-nvvm==13.2.*"
pip install torch --index-url https://download.pytorch.org/whl/cu132
python -m pytest
python -m bench.bench
```

## How it was measured

- Both kernels get the same 154,880 made-up scores per row, with 1 to 256 rows, and take turns in random order.
- The numbers are medians of 30 rounds. The same kernel timed twice differed by at most 2.4%.
- The kernel has to match an exact 64-bit answer in every test before it's timed.

Every number is in [RESULTS.md](RESULTS.md).

## Where it's slower, and its limits

- **Few tokens kept:** vLLM's kernel then already runs close to the speed of the GPU's memory. The
  gap grows to 10 to 22% with a larger vocabulary (248,320 tokens).
- **Slow path.** If one score is far above the sampled guess, or over 16,384 scores land in the cutoff
  buckets, the row goes through a slower exact search. With a forced token at 8 rows that took 426 µs
  against vLLM's 48. With all scores equal it was the other way round: 489 µs against 3,075.
- **One GPU.** v1 and v2 are CUDA only, tuned and timed on this laptop. v0 also compiles for AMD
  but has never run there.
- **One stream.** Two streams can't call it at the same time, because they'd share its workspace.
- **Small part of the total.** In [an open pull request](https://github.com/vllm-project/vllm/pull/75263) for vLLM, on an AMD MI455X, this step took about 130 µs
  of a 9.2 ms decode step. That's 1.4%.
- **Not vLLM's first choice on NVIDIA.** There, vLLM uses FlashInfer's sampler where it can. We didn't race that one.

## Files

| | |
|---|---|
| `kernels/nvidia/v2_skip_reads.cu` | The best kernel |
| `kernels/nvidia/v0_radix.hip` | The simplest one. Read this first |
| `RESULTS.md` | Every number, with the machine and settings |
| `LOG.md` | Every attempt, and what was learned |
| `baselines/vllm_triton/` | vLLM's kernel, unmodified |
| `topk_topp/reference.py` | The exact answer in 64-bit floats |
| `tests/`, `bench/` | Correctness and timing |

[Apache-2.0](../LICENSE). `baselines/vllm_triton/` is vLLM's, under [its own copy](baselines/vllm_triton/LICENSE) of the same license.
