# GPU kernels written by AI agents

A kernel is the small program that does the heavy math on a GPU. Here AI agents write one for a given chip, test it
against an exact answer, race it against the best public version, and improve it. You can run the agents yourself.

| Project | What it does | Result so far |
|---|---|---|
| [flash-attention](flash-attention/) | The core step of every transformer | **NVIDIA:** keeps up with PyTorch's best kernels. **Intel:** 1.3 to 2.1x faster than PyTorch |
| [gated-deltanet](gated-deltanet/) | Attention with a memory that never grows | **NVIDIA:** 1.5 to 2.5x faster than flash-linear-attention's own kernels, up to 1.24x faster than FlashQLA |
| [sampler](sampler/) | Picks which tokens a model may choose next | **NVIDIA:** 1.2 to 1.7x faster than vLLM when many tokens are kept, usually up to 18% slower when few are |

New here? Start with [flash-attention](flash-attention/). Each README explains its idea without assuming you know
GPU kernels, and says where the kernel is slower.

## The agent loop

```
python loop/improve.py gated-deltanet rtx5060 --name my-run --agent claude
```

Several agents each try their own idea. Every version must pass the tests before it's timed, and the best kernels and
lessons go into the next round. This is a real run, where agents made the Intel kernel up to 2x faster:

![Speed of every attempt on the Intel GPU](flash-attention/runs/intel/attempts.svg)

Every attempt is saved with its idea, result and code, including the failures. [How it works](loop/)

## Who wrote what

Everything was written by Claude Code, in two ways:

| | Kernels |
|---|---|
| **By the agent loop** | Gated DeltaNet v5, Flash Attention for Intel v3. Both are the fastest here for their job |
| **Directly, in one session** | All the others, plus the references, tests, benchmarks and the loop itself |

Everything so far ran on one laptop, which has both an NVIDIA RTX 5060 and a small Intel GPU. The references and tests
don't depend on the chip.

[IDEAS.md](IDEAS.md) has what else is worth building, and [STATUS.md](STATUS.md) has where things stand.
