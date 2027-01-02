# Agentic kernels

**Coding agents write faster versions of the math inside AI models, and tests and races decide which ones stay.** A kernel is the small program that does one heavy step of a model on a chip. The
chip maker or an expert usually tunes it by hand, again for every chip. Here the coding agent you already have does it, and what it learned is passed on to the next one.

It works on NVIDIA GPUs, Intel GPUs, Intel NPUs (the AI chip in many new laptops) and CPUs.

One of three connected projects. [agentic-attention](https://github.com/WarpRomo/agentic-attention) improves ML compilers, which turn whole models
into kernels, and [agentic-compute-proofs](https://github.com/WarpRomo/agentic-compute-proofs) checks and proves optimizations in Lean.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
flowchart TB
    S["Starting kernel"] --> A[AI agent]
    A -- "new version" --> T["Tests against an exact reference,<br/>then timing on the chip"]
    T -- "wrong or slower" --> A
    T -- "new best" --> K["Best kernel + lessons"]
    K -- "next round" --> A
    K -- "new chip" --> N["AI agent on another chip,<br/>same loop"]
    classDef ours fill:#1f6feb,stroke:#1f6feb,color:#ffffff
    class A,N ours
```

## What you can use it for

- **Make a kernel faster on your chip.** In [24 tries](gated-deltanet/runs/first/), agents made our Gated DeltaNet kernel [7% faster on average](gated-deltanet/RESULTS.md#where-v5s-lead-comes-from) on an RTX 5060, and 17% at the best size.
- **Take a kernel to another chip.** With the Intel GPU's Flash Attention kernel and lessons to read, an agent wrote one for the CPU that is [1.7x as fast as PyTorch's](flash-attention/runs/cpu/).
- **Get a kernel onto an Intel NPU,** [as an OpenVINO graph](gated-deltanet/kernels/npu-graph/) or [in C](gated-deltanet/kernels/npu/).
- **Test a kernel you already have.** [Two commands](docs/setup.md#test-a-kernel-you-already-have) check its answers and race it against public kernels.
- **Use a finished kernel.** [Call Flash Attention or Gated DeltaNet from PyTorch](agentic_kernels/), or take the [code](flash-attention/kernels/) for NVIDIA GPUs, Intel GPUs and CPUs.

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/results-dark.svg">
  <img alt="Average speed of our kernels compared with the best public ones: Flash Attention on the Intel GPU 1.7x, on the CPU 1.7x, on the NVIDIA GPU 1.00x, Gated DeltaNet 1.23x, sampler 1.44x with many tokens kept and 0.93x with few" src="docs/results-light.svg" width="600">
</picture>

All on one laptop, with an RTX 5060 and a Core Ultra 7 255HX that has its own GPU and NPU. Speeds are geometric means over all sizes tested. [How sure we are of each one, with the data](docs/CLAIMS.md)

| Kernel | Chip | Our speed |
|---|---|---|
| [Flash Attention](flash-attention/), the step where each word looks at all the others | Intel GPU | **1.7x** PyTorch, 1.5x when called from PyTorch as in a model |
| | CPU | **1.7x** PyTorch |
| | NVIDIA GPU | Level with PyTorch |
| [Gated DeltaNet](gated-deltanet/), attention with a memory of fixed size, used in Qwen3.5 | NVIDIA GPU | **1.23x** FlashQLA, the fastest public one we found |
| | Intel NPU | **1.3x** [the graph llama.cpp builds for newer Intel NPUs](gated-deltanet/bench/npu/rivals/llamacpp.py), rewritten by us in Python (three starts). Slower than the same laptop's CPU (0.62x) and built-in GPU (0.71x) |
| [Sampler](sampler/), picks which words a model may say next | NVIDIA GPU | **1.44x** vLLM when many words are possible, 0.93x when few are, and 4 to 9x slower when one is forced |

The loop's agents wrote the winners for Flash Attention on the Intel GPU and the CPU, and for Gated DeltaNet on the NVIDIA GPU, where we changed one part by hand. Claude Code wrote the others directly, and fixed one fault in the Intel GPU's. Each kernel's page has every size and how
it was measured.

**A whole model gains much less,** because attention is only part of its time: a small one with random weights ran 1.16x as fast on the Intel GPU and 1.04 to 1.12x on the CPU. One
with Qwen3.5's layer sizes gained 1 to 3% on the NVIDIA GPU. [Details](agentic_kernels/#is-it-faster)

## Try it

You need Python 3.11 or newer, git and `g++` on Linux. On Windows, do all of this inside WSL2. This sets up the CPU:

```
git clone https://github.com/WarpRomo/agentic-kernels && cd agentic-kernels
python3 -m venv .venv && . .venv/bin/activate
pip install numpy pytest
pip install torch --index-url https://download.pytorch.org/whl/cpu
python loop/loop.py setup log-linear-attention cpu    # compiles, tests and times it. About a minute if nothing else runs
```

Then open the folder in your coding agent and ask for what you want. It follows [AGENTS.md](AGENTS.md). A good first task is [log-linear attention](log-linear-attention/): it has only a plain kernel, so there's much to gain.

| You want to | Ask your agent |
|---|---|
| **Tune a kernel** | "Tune log-linear-attention on my CPU" |
| **Take a kernel to another chip** | "Take the Intel GPU's flash-attention kernel to my CPU" |
| **Read the lessons** | "What have the agents learned?" |
| **Add a chip or a kernel** | "Add my chip to flash-attention" |

A round used 160,000 to 1 million new tokens in five rounds we measured, and up to 2.1 million with `--long`. The agents' code runs on your computer as you, [without a sandbox](loop/#safety).

The chip descriptions are of our laptop, so check yours before you start. [Setup for GPUs and the NPU, and everything as commands](docs/setup.md)

## How it works

1. **A new agent starts each round.** It gets the best kernel, notes on earlier tries, a description of the chip and the lessons that fit.
2. **It changes the kernel and hands it in,** by default up to four times.
3. **The loop checks the answers** against a slow, exact version, with odd sizes and hard inputs. The agent can't change these tests. A kernel that fails them is never timed. Some projects also have hidden tests. A kernel that fails those can't be the best.
4. **The loop races it** against the best kernel and an exact copy of that one. A new kernel has to win by more than the copy is off.
5. **The agent writes down what it learned,** and the loop adds what it measured. Later runs and other chips start with these lessons.

[More about the loop](loop/)

## What an agent found

In attention, every word is compared with all the others. The plain kernel read the other words from memory again for each word, and memory is slow. An agent changed it to
handle several words at once, so that one trip serves all of them. With that, its [first try](flash-attention/runs/intel-long/) on the Intel GPU was 14x as fast as the plain kernel it started from.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/one-trip-dark.svg">
  <img alt="Before: six words make six trips to memory. After: six words share one trip." src="docs/one-trip-light.svg" width="600">
</picture>

The agent wrote this down as a lesson, with how to notice the same problem on another chip. [Every try of an earlier run on the same chip](flash-attention/runs/intel/), with its idea and code.

## How we test and measure

- **Answers first:** the slow version calculates in 64 bits. A kernel may be off by a fixed amount, or for Flash Attention by at most 1.5 times as much as a trusted 16-bit version.
- **Hidden tests:** Flash Attention, Log-Linear Attention and Gated DeltaNet on GPUs have tests that agents never see. We planted faults in copies of kernels to see if the tests catch them.
- **Fair races:** all kernels take turns on the same inputs, next to the best public one we could find. An exact copy of a kernel shows how far off the timing is.
- **Who did what:** every kernel's page says if an agent in the loop, Claude Code directly or a person made it, and lists what failed.

[What the loop checks](loop/#what-the-loop-checks) · [Design choices](docs/design.md)

## Limitations

- Measured on one laptop, with random inputs and mostly one layer at a time.
- Kernels are tested, not proven correct.
- We ran the agents with Claude Code only.
- Two questions are open: whether the loop does better than a plain coding agent with the same tests and timer, and whether kernels and lessons from one chip help on another. In [our one check](loop/LEARNED.md), an agent without them wrote a CPU kernel that reached 96% of our best one's speed.
- A faulty C kernel can make Windows reset the NPU. [The checks that run first, and what they don't cover](gated-deltanet/kernels/npu/#is-it-safe).

## Related work and links

[Setup and commands](docs/setup.md) · [Design choices](docs/design.md) · [What each run taught us](loop/LEARNED.md) ·
[Related work, credit and who wrote the code](docs/design.md#built-on) · [License: Apache-2.0](LICENSE)
