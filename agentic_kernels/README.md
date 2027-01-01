# Use the kernels from PyTorch

It has one kernel: [Flash Attention](../flash-attention/), on a CPU or an Intel GPU, for models in `float16` only.

```
git clone https://github.com/WarpRomo/agentic-kernels && cd agentic-kernels
pip install .
python agentic_kernels/example.py          # on a CPU
python agentic_kernels/example.py xpu      # on an Intel GPU
```

It needs Linux (or WSL) and `g++`. The first call compiles the kernel for your chip, which takes a few seconds.

- **CPU:** a processor with AVX2.
- **Intel GPU:** PyTorch from `https://download.pytorch.org/whl/xpu`, and Intel's [GPU runtime](https://github.com/intel/compute-runtime/releases) with its `intel-ocloc` package.

```python
from agentic_kernels import flash_attention

with torch.inference_mode():
    y = flash_attention(q, k, v, is_causal=True)  # [batch, heads, length, 64 or 128], torch.float16
```

It takes the same arguments as PyTorch's `scaled_dot_product_attention`, so in most models you only swap that one call. [The example](example.py)
does it in a small language model and times both.

## Is it faster?

On a Core Ultra 7 255HX and its built-in GPU, with PyTorch 2.16:

| Compared with | CPU | Intel GPU |
|---|---:|---:|
| PyTorch's attention, the call alone, average over 16 sizes | **1.66x** (1.24 to 2.78x) | **1.53x** (1.15 to 2.03x) |
| The example's whole model in `float16` | **1.08x** | **1.16x** |
| The same model in `float32` | 1.22x | 2.5x |
| The same model in `bfloat16`, with PyTorch's attention | 1.04x, so nearly level | 1.16x |

Attention is only a part of a model's work, so a whole model gains less. On the CPU, if yours already runs in `bfloat16`, switching to `float16` for this kernel brings little, and in four of nine starts ours was no
faster. All numbers: [CPU](../flash-attention/RESULTS.md#called-from-pytorch-on-the-cpu), [Intel GPU](../flash-attention/RESULTS.md#called-from-pytorch-on-the-intel-gpu).

**If you time it on an Intel GPU,** read a value of the answer back before you stop the clock, for example with `y[-1, -1, -1, -1].item()`. On our computer `torch.xpu.synchronize()` often returned too early, also for PyTorch's own attention.

**Under WSL2, copying a tensor to the Intel GPU sometimes stalled** for 20 seconds or more on our computer. It was PyTorch's own copy, and it happened without our kernel too.

## What it doesn't do

These raise a `ValueError` that says why. It never uses PyTorch's own attention instead without telling you.

- **Training.** It has no gradients. Call it under `torch.inference_mode()` or `torch.no_grad()`.
- **Other number types.** Only `torch.float16`, so a model in `float32` or `bfloat16` has to be turned with `model.half()` first.
- **Other sizes of a head** than 64 or 128 channels.
- **Masks,** except `is_causal=True`. Also no dropout and no other scale.

**NaN and infinity in a hidden token.** With `is_causal=True`, a token shouldn't see later ones. If a later token's `v` is NaN or infinite, it can still turn earlier answers into NaN, because 0 times NaN is NaN. How many tokens back that
reached in our tests with up to 600 tokens:

| | Ours | PyTorch's own |
|---|---:|---:|
| CPU | 0 | up to 300 |
| Intel GPU | up to 23 | up to 63 |

Ours on the Intel GPU can't reach back more than 24. In `k` it reached 0 tokens everywhere. Ordinary numbers in hidden tokens never matter.

`flash_attention_fits(q, k, v)` says beforehand if it can take these tensors.

## With torch.compile

It works inside a compiled model. On the Intel GPU we only tested that PyTorch can trace it, not with the code it generates. Inside, it is one step: the operator `torch.ops.agentic_kernels.flash_attention(q, k, v, is_causal)`.

## Test it

```
python -m pytest agentic_kernels                                          # this function, on every chip that is there
cd flash-attention && CHIP=cpu python -m pytest tests --impl package      # the kernel's exact tests, called through PyTorch
CHIP=cpu python -m bench.bench_cpu --impl package pytorch                 # the race, with the whole call timed
CHIP=intel python -m bench.bench_intel --impl package pytorch-call        # the same on an Intel GPU
```
