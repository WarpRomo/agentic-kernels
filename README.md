# Agentic kernels

GPU kernels written and tuned by AI agents. A kernel is the small program that does the heavy math on a GPU. Here agents
write one for a given chip, test it against an exact answer, race it against the best public version, and improve it.
You can run the agents yourself.

| Project | What it does | Result so far |
|---|---|---|
| [flash-attention](flash-attention/) | The core step of every transformer | **NVIDIA:** keeps up with PyTorch's best kernels. **Intel:** 1.3 to 2.1x faster than PyTorch |
| [gated-deltanet](gated-deltanet/) | Attention with a memory that never grows | **NVIDIA:** 1.5 to 2.5x faster than flash-linear-attention's own kernels, 11% faster than FlashQLA on average |
| [sampler](sampler/) | Picks which tokens a model may choose next | **NVIDIA:** 1.2 to 1.7x faster than vLLM when many tokens are kept, usually up to 18% slower when few are |

New here? Start with [flash-attention](flash-attention/). Each README explains its idea without assuming you know
GPU kernels, and says where the kernel is slower.

## The agent loop

Open this repo in your coding agent and ask it to tune a kernel on your chip. Each round a new agent tries its ideas, every version
must pass the tests before it's timed, and the best kernel and the lessons go to the next agent. Lessons are kept in a knowledge
base, together with what was measured on each chip. [How it works](loop/)

This is a real run of an earlier version of the loop, where agents made the Intel kernel up to 2x faster:

![Speed of every attempt on the Intel GPU](flash-attention/runs/intel/attempts.svg)

Every attempt is saved with its idea, result and code, including the failures.

## Who wrote what

Everything was written by Claude Code, in two ways:

| | Kernels |
|---|---|
| **By the agent loop** | Gated DeltaNet v5, Flash Attention for Intel v3. Both are the fastest here for their job |
| **Directly, in one session** | All the others, plus the references, tests, benchmarks and the loop itself |

Everything so far ran on one laptop, which has both an NVIDIA RTX 5060 and a small Intel GPU. The references and tests
don't depend on the chip.

## What's next

- **Gated DeltaNet with 16-bit math everywhere.** A first test was [up to 20% faster](gated-deltanet/RESULTS.md#where-v5s-lead-comes-from) than v5.
- **A real model.** Qwen3.5-0.8B uses Gated DeltaNet in 18 of its 24 layers. How much faster does the whole model get?
- **What helps an agent on a new chip?** Lessons from another chip, its finished kernel, both, or neither. The
  [experiment](loop/README.md#the-experiment) is built but hasn't run yet. It starts with
  [Log-Linear Attention](log-linear-attention/), from NVIDIA to a CPU.
- **A third, very different chip,** such as a Google TPU.

See also [agentic-attention](https://github.com/WarpRomo/agentic-attention), a companion project.

## Credit

- `sampler/baselines/vllm_triton/` is an unmodified copy of [vLLM](https://github.com/vllm-project/vllm)'s kernel, under Apache-2.0.
  [Where it came from](sampler/baselines/vllm_triton/PROVENANCE.md).
- Everything else was written here. Each README lists the papers and code it learned from.

[Apache-2.0](LICENSE).
