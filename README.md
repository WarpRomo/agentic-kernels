# GPU kernels written by AI agents

A kernel is the small program that does the heavy math on a GPU. Here an AI agent writes one for a given chip,
tests it against an exact answer, races it against the best public version, and improves it. Each project works
on its own.

| Project | What it does | Result so far |
|---|---|---|
| [flash-attention](flash-attention/) | The core step of every transformer | **NVIDIA:** keeps up with PyTorch's best kernels. **Intel:** faster than PyTorch in 11 of 16 tests, up to 1.84x |
| [gated-deltanet](gated-deltanet/) | Attention with a memory that never grows | **NVIDIA:** 1.2 to 2.3x faster than flash-linear-attention's own kernels, about level with FlashQLA |
| [sampler](sampler/) | Picks which tokens a model may choose next | **NVIDIA:** 1.2 to 1.7x faster than vLLM when many tokens are kept, usually up to 18% slower when few are |

New here? Start with [flash-attention](flash-attention/). Each README explains its idea without assuming you know
GPU kernels, and says where the kernel is slower.

## How it works

1. A project fixes what the kernel must do, with an exact reference and tests.
2. The agent writes a version, and it must pass every test before it's timed.
3. It switches parts off to see where the time goes, then tries one idea at a time.
4. Every attempt goes in the project's `LOG.md`, including the failures.

The kernels were written by Claude Code. Everything so far ran on one laptop, which has both an NVIDIA RTX 5060
and a small Intel GPU. The references and tests don't depend on the chip.

[IDEAS.md](IDEAS.md) has what else is worth building, and [STATUS.md](STATUS.md) has where things stand.
