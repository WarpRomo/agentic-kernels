# Flash Attention, written by AI agents

This is attention, the core step of every transformer, written from scratch by AI agents for three
chips. On an NVIDIA GPU it keeps up with PyTorch's best kernels. It's faster than PyTorch on an Intel laptop GPU (1.3 to 2.0x) and
on a laptop CPU (1.3 to 3.5x).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/chart-dark.svg">
  <img alt="Speed compared with PyTorch" src="results/chart-light.svg" width="600">
</picture>

| Chip | Compared with | Faster | About the same (within 2%) | Slower |
|---|---|---:|---:|---:|
| NVIDIA GPU (RTX 5060 Laptop) | PyTorch's Flash Attention | 9 | 9 | 2 |
| NVIDIA GPU (RTX 5060 Laptop) | PyTorch's cuDNN kernel | 10 | 7 | 3 |
| Intel GPU (built into a Core Ultra 7 255HX) | PyTorch | 16 | 0 | 0 |
| CPU (Core Ultra 7 255HX) | PyTorch | 16 | 0 | 0 |

## Who wrote what

| Kernel | Written by |
|---|---|
| NVIDIA GPU v1 to v4, Intel GPU v0 to v2 | Claude Code, directly in one session |
| **Intel GPU v3, the best for 64 channels** | [The agent loop](../loop/): three agents, two rounds, 24 attempts, starting from v2 |
| **Intel GPU v4, the best for 128 channels with a causal mask** | [The agent loop, one long run](runs/intel-long/): two agents one after the other, 11 attempts, starting from the plain v0 |
| **CPU v1** | [The agent loop](runs/cpu/): one agent, two tries, starting from the plain v0, with the Intel GPU's kernel and lessons to read |

On the Intel GPU, v2 lost to PyTorch in 4 of 16 tests. So three agents got that kernel, the finished NVIDIA one and the lessons from
both, and were asked to fix the slow cases:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="runs/intel/attempts-dark.svg">
  <img alt="Speed of every attempt, compared with v2" src="runs/intel/attempts-light.svg" width="600">
</picture>

The big win was simple: ask memory for 512 bytes at a time, not 32. Fitting more rows into each thread helped at first,
but not once the reads were fixed. [Every attempt](runs/intel/) is saved, with its idea and code.

**Then the same job from zero.** Two agents got only the plain kernel and none of our other kernels or lessons. The first reached 18.9x
the speed of the plain kernel, the second 19.2x. That puts v4 level with v3 overall: 7 to 13% faster with a causal mask at 128 channels, up to 3%
slower at 64. [What they tried, and their journals](runs/intel-long/)

**Fixed after the run:** v4 turned an infinity in the last row of V into NaN when the length isn't a multiple of 16. Finite inputs were never
affected, and v0 to v3 never had this fault. [What was wrong](LOG.md#a-fault-that-every-test-missed)

**On a CPU.** One agent got the plain CPU kernel, plus the Intel GPU's kernel and its eight lessons. Its first try was already 19.7x as fast as the plain kernel. It moved the main idea over: work on
several rows at once, so that every value read from memory is used several times. Six of the eight lessons weren't tried. [What it tried and learned](runs/cpu/)
Another agent got neither the kernel nor the lessons, and [reached 96% of this kernel's speed](runs/cpu-alone/). So they may not have been needed.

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
chip at once. None of the kernels listed below do this, but that wasn't a thorough search.

## Try it

**To call the CPU and Intel GPU kernels from PyTorch:** [agentic_kernels](../agentic_kernels/). The commands here test and time the kernels.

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

For a CPU, install PyTorch from `https://download.pytorch.org/whl/cpu`, then run `CHIP=cpu python -m pytest` and `CHIP=cpu python -m bench.bench_cpu`. The CPU needs AVX2, FMA and F16C.

## How it was measured

- Every kernel gets the same random inputs, and takes turns in random order so heat affects all alike.
- The numbers are medians of 30 rounds on the NVIDIA GPU and 12 on the Intel GPU and 45 on the CPU, from 512 to 8,192 tokens (4,096 on the Intel GPU and the CPU).
- On the CPU, our kernel and PyTorch ran in separate programs, so that their threads couldn't get in each other's way.
- Our kernels have to pass every test against an exact 64-bit answer before they're timed.
- On NVIDIA, the same kernel timed twice differed by at most 0.9%.

Every number is in [RESULTS.md](RESULTS.md).

## Where it's slower, and what it can't do

- **NVIDIA GPU:** up to 4% slower than PyTorch in 5 of the 40 comparisons. PyTorch is already at about 90% of
  what this GPU can do, so nobody can win by much.
- **Intel GPU:** not slower in any of the 16 tests. But PyTorch may not be tuned for this chip, so the lead could shrink on
  other Intel GPUs.
- **CPU:** not slower in any of the 16 tests. The lead is smallest without a mask at 4,096 tokens, and smaller in PyTorch's fastest runs. [The numbers](RESULTS.md#cpu)
- **Accuracy:** 2 to 7% more rounding error than PyTorch's Flash kernel on NVIDIA (the largest single error up to 43% higher), less than PyTorch on the Intel GPU.
- Head sizes 64 and 128 only, in BF16 or FP16 (FP16 only on the Intel GPU and the CPU). No dropout, padding mask or gradients.
- Tuned and measured on one laptop. Bigger GPUs will want other block sizes.
- Random inputs, one layer at a time. The CPU and Intel GPU kernels were also timed in [a small whole model](RESULTS.md#a-whole-small-model-on-the-cpu), and there they gain much less.

## Files

| | |
|---|---|
| `kernels/nvidia/v1_textbook.cu` | The usual method. Read this first |
| `kernels/nvidia/v3_less_waiting.cu` | The best NVIDIA kernel |
| `kernels/intel/v0_plain.cl` | The formula, written the obvious way. New runs of the loop on the Intel GPU start here |
| `kernels/intel/v3_agent_loop.cl` | Best on the Intel GPU for 64 channels |
| `kernels/intel/v4_long_run.cl` | Best on the Intel GPU for 128 channels with a causal mask |
| `kernels/cpu/v1_agents.cpp` | The best CPU kernel |
| `runs/intel/`, `runs/intel-long/`, `runs/cpu/` | Everything the agents tried |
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

[Apache-2.0](../LICENSE).
