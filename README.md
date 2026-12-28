# GPU kernels written by AI agents

A kernel is the small program that does the heavy math on a GPU. Here an AI agent writes one for a
given chip, tests it against an exact answer, times it against the best public version, and
improves it. Each project works on its own.

| Project | What it is | Result on an RTX 5060 Laptop |
|---|---|---|
| [flash-attention](flash-attention/) | The core step of every transformer | Keeps up with PyTorch's two best kernels: from 4% slower to 17% faster than its Flash backend |
| [sampler](sampler/) | Picking which tokens a model may choose next | 1.2 to 1.7x faster than vLLM when many tokens are kept, usually up to 18% slower when few are |

## How it works

1. A project fixes what the kernel must do, with an exact reference and tests.
2. The agent writes a version, and it must pass every test before it's timed.
3. It switches parts off to see where the time goes, then tries one idea at a time.
4. Every attempt goes in the project's `LOG.md`, including the failures.

The kernels were written by Claude Code. So far everything has run on one NVIDIA GPU. The reference and tests
don't depend on the chip, and moving a kernel to a second one is the next step.

[IDEAS.md](IDEAS.md) has what else is worth building, and [STATUS.md](STATUS.md) has where things stand.
