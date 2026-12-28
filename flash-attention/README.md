# Flash Attention, written by an AI agent

This is attention, the core step of every transformer, written from scratch by Claude Code for two
different chips. On an NVIDIA GPU it keeps up with PyTorch's best kernels, and on an Intel laptop GPU
it's up to 1.84x faster than PyTorch.

![Speed compared with PyTorch](results/chart.svg)

| Chip | Compared with | Faster | About the same (within 2%) | Slower |
|---|---|---:|---:|---:|
| NVIDIA RTX 5060 Laptop | PyTorch's Flash Attention | 9 | 9 | 2 |
| NVIDIA RTX 5060 Laptop | PyTorch's cuDNN kernel | 10 | 7 | 3 |
| Intel GPU in the same laptop | PyTorch | 11 | 1 | 4 |

## The idea

**What attention does.** Each word (token) scores every other word, turns the scores into weights that add
up to 1, and takes a weighted average. With 4,096 tokens that's a table of 16 million scores.

**Why it's slow.** The table is too big for the GPU's small, fast on-chip memory. Writing it to main GPU
memory and reading it back takes longer than the math.

**What Flash Attention does.** It never stores the table. It works through one small tile at a
time and keeps only a running answer:

```
              all tokens  →
           ┌──────┬──────┬──────┬──────┐
a few rows │tile 1│tile 2│tile 3│tile 4│  →  running answer for these rows
           └──────┴──────┴──────┴──────┘
             done   done   now    next (already loading)
```

**The catch.** Weights are `exp(score)`, which overflows for large scores. The usual fix is to subtract the
row's largest score first. But with tiles, you don't know the largest until the end. So the usual kernel
keeps the largest *so far* and rescales its running answer after every tile.

**What ours does differently: it guesses.** It takes the largest of the first 16 scores and sticks with
it. The exact value cancels out at the end, so a guess is fine as long as nothing overflows. If the
numbers do get too big, it corrects the guess, which is rare.

That saves work. It also frees registers, each thread's private memory, so more threads fit on the
chip at once. I haven't seen this in the kernels I read, but I haven't searched thoroughly.

## Try it

You need Linux or WSL2. For an NVIDIA GPU:

```
pip install numpy pytest "nvidia-cuda-nvcc==13.2.*" "nvidia-nvvm==13.2.*"
pip install torch --index-url https://download.pytorch.org/whl/cu132
python -m pytest
python -m bench.bench
```

For an Intel GPU, install PyTorch from `https://download.pytorch.org/whl/xpu` along with `pyopencl`, plus
Intel's [GPU runtime](https://github.com/intel/compute-runtime/releases). Then run
`python -m pytest` and `python -m bench.bench_intel`.

## How it was measured

- Every kernel gets the same random inputs, and takes turns in random order so heat affects all alike.
- The numbers are medians of 30 rounds on NVIDIA and 12 on Intel, from 512 to 8,192 tokens (4,096 on Intel).
- Our kernels have to pass every test against an exact 64-bit answer before they're timed.
- On NVIDIA, the same kernel timed twice differed by at most 0.9%.

Every number is in [RESULTS.md](RESULTS.md).

## Where it's slower, and what it can't do

- **NVIDIA:** up to 4% slower than PyTorch in 5 of the 40 comparisons. PyTorch is already at about 90% of
  what this GPU can do, so nobody can win by much.
- **Intel:** 5 to 38% slower in 4 of 16 tests, all with a head size of 128 and at most 2,048 tokens. PyTorch may not
  be tuned for this chip, so the wins could shrink on other Intel GPUs.
- **Accuracy:** 2 to 7% more rounding error than PyTorch's Flash kernel on NVIDIA, less than PyTorch on Intel.
- Head sizes 64 and 128 only, in BF16 or FP16 (FP16 only on Intel). No dropout, padding mask or gradients.
- Tuned and measured on one laptop. Bigger GPUs will want other block sizes.
- Random inputs, one layer at a time. I haven't timed a whole model.

## Files

| | |
|---|---|
| `kernels/nvidia/v1_textbook.cu` | The usual method. Read this first |
| `kernels/nvidia/v3_less_waiting.cu` | The best NVIDIA kernel |
| `kernels/intel/v2_short_q.cl` | The best Intel kernel |
| `RESULTS.md` | Every number, with the machine and settings |
| `LOG.md` | Every attempt, including what failed |
| `attention/reference.py` | The exact answer in 64-bit floats |
| `tests/`, `bench/` | Correctness and timing |

**Adding a chip:** put its kernels in `kernels/<chip>/`, with the same inputs and outputs. The
reference and the tests stay the same, and `attention/intel.py` shows how small the glue is.

## Learned from

[Flash Attention](https://arxiv.org/abs/2205.14135),
[flash-attention-minimal](https://github.com/tspeterkim/flash-attention-minimal), and Gau Nernst's
[write-up for the RTX 5090](https://gau-nernst.github.io/fa-5090), which showed how much bank
conflicts and prefetching matter. The code here was written from scratch.

Apache-2.0.
