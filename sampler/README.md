# agent-kernels

AI agents write a GPU kernel for AMD's MI300X, and we measure it against the best one
people use today.

**Status, Dec 28, 2026: the setup works. There is no fast kernel yet, and nothing has run
on an MI300X.** The numbers below are from a laptop GPU and only show that the pipeline runs.

## The kernel

Each time a language model writes a token, it gives a score (a logit) to every token it
knows, often 150,000 to 250,000 of them. **Top-k** keeps the k best. **Top-p** keeps the
smallest group of best tokens whose probabilities add up to p. Everything else is set to
minus infinity so that it can't be picked. This runs on every step for models whose default
settings use it, such as GLM-5.3 (top-p 0.95) and Qwen3.8 (top-k 20, top-p 0.95).

**The one to beat** is the kernel in vLLM, a widely used LLM server. It is written in
Triton, shares one design across NVIDIA and AMD, and was rewritten in December 2026.

**Why there may be room on AMD.** Finding the cut means counting tokens into buckets.
vLLM's authors note that Triton's bucket counting is slow on AMD, so there they use 128
coarse buckets and more passes, instead of the 8192 used on NVIDIA. A kernel written in HIP,
AMD's own GPU language, can use the chip's fast on-chip counters directly.

## What is here

| | |
|---|---|
| `kernels/topk_topp/v0_radix.hip` | Our starting kernel: simple, exact and slow |
| `baselines/vllm_triton/` | vLLM's kernel, unmodified |
| `agent_kernels/reference.py` | The exact answer in 64-bit PyTorch, and a checker |
| `tests/` | Ties, extreme values, odd sizes, mixed settings, random problems |
| `bench/bench.py` | Times every kernel the same way |
| `docs/candidates.md` | Why this kernel and not another |
| `PLAN.md` | Next steps and cost |

The same `.hip` file compiles for MI300X with `hipcc` and for NVIDIA with `nvcc`, so
correctness can be checked on a laptop first.

## Run it

You need Linux, a GPU, PyTorch and Triton. On AMD you also need ROCm's `hipcc`. On NVIDIA,
`nvcc` must match your PyTorch's CUDA version. For CUDA 13.2:

```
pip install torch triton numpy pytest "nvidia-cuda-nvcc==13.2.*" "nvidia-nvvm==13.2.*"
```

```
python -m pytest
python -m bench.bench
```

To check that a kernel compiles for MI300X without owning one:

```
python -m agent_kernels.build kernels/topk_topp/v0_radix.hip --arch gfx942
```

## Laptop results

Microseconds per call, median of 20. Lower is better. 154,880 tokens, as in GLM-5.3.

| Input and settings | Rows | Our v0 | vLLM | v0 is slower by |
|---|---:|---:|---:|---:|
| Peaked, top-p 0.95 | 8 | 1,214 | 48 | 25.2x |
| Peaked, top-p 0.95 | 256 | 12,144 | 1,027 | 11.8x |
| Peaked, top-k 20 and top-p 0.95 | 8 | 156 | 43 | 3.6x |
| Peaked, top-k 20 and top-p 0.95 | 256 | 1,596 | 1,005 | 1.6x |
| Zipf, top-p 0.9 | 8 | 4,282 | 99 | 43.4x |
| Zipf, top-p 0.9 | 256 | 42,871 | 2,197 | 19.5x |
| Zipf, top-k 50 | 8 | 89 | 42 | 2.1x |
| Zipf, top-k 50 | 256 | 1,167 | 991 | 1.2x |

v0 is slower in every case here. That is expected: it reads each row many times and gives a
whole row to one group of threads. As a check on the timer, vLLM's kernel was also timed
against itself: the two medians differed by at most 1.8%.

Hardware: NVIDIA RTX 5060 Laptop (8 GB) under WSL2. Software: PyTorch 2.16.0+cu132,
Triton 3.9.0. Raw data, versions and the exact command are in `results/`.

**What these numbers can't tell you:** how either kernel does on an MI300X. The inputs are
also synthetic. "Peaked" imitates a confident model. "Zipf" makes top-p keep over ten
thousand tokens, which is a worst case.

## License

Apache-2.0.
