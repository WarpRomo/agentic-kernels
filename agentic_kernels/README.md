# Use the kernels from PyTorch

It has one kernel: [Flash Attention](../flash-attention/) on a CPU, for models in `float16` only.

```
git clone https://github.com/WarpRomo/agentic-kernels && cd agentic-kernels
pip install .
python agentic_kernels/example.py
```

It needs Linux (or WSL), `g++`, and a processor with AVX2. The first call compiles the kernel for your processor, which takes a few seconds.

```python
from agentic_kernels import flash_attention

with torch.inference_mode():
    y = flash_attention(q, k, v, is_causal=True)  # [batch, heads, length, 64 or 128], torch.float16
```

It takes the same arguments as PyTorch's `scaled_dot_product_attention`, so in most models you only swap that one call. [The example](example.py)
does it in a small language model and times both.

## Is it faster?

On a Core Ultra 7 255HX, with PyTorch 2.16:

| Compared with | How much faster |
|---|---:|
| PyTorch's attention, the call alone | **1.66x** on average over 16 sizes, 1.24 to 2.78x |
| The example's whole model in `float16` | **1.08x** on average over nine starts. Alone, the example gave 1.13 to 1.19x |
| The same model in `float32` | 1.22x |
| The same model in `bfloat16`, with PyTorch's attention | 1.04x, so nearly level |

Attention is only a part of a model's work, so a whole model gains less. If yours already runs in `bfloat16`, switching to `float16` for this kernel brings little.
In three of the nine starts ours was no faster. [All numbers](../flash-attention/RESULTS.md#called-from-pytorch)

## What it doesn't do

These raise a `ValueError` that says why. It never uses PyTorch's own attention instead without telling you.

- **Training.** It has no gradients. Call it under `torch.inference_mode()` or `torch.no_grad()`.
- **Other number types.** Only `torch.float16`, so a model in `float32` or `bfloat16` has to be turned with `model.half()` first.
- **Other sizes of a head** than 64 or 128 channels.
- **Masks,** except `is_causal=True`. Also no dropout and no other scale.

A token that `is_causal` hides leaves no trace in earlier ones, also if it's NaN or infinite. PyTorch's own attention on a CPU lets a NaN in `v` through.

`flash_attention_fits(q, k, v)` says beforehand if it can take these tensors.

## With torch.compile

It works inside a compiled model. There it's one step, the operator `torch.ops.agentic_kernels.flash_attention(q, k, v, is_causal)`.

## Test it

```
python -m pytest agentic_kernels                                          # this function
cd flash-attention && CHIP=cpu python -m pytest tests --impl package      # the kernel's exact tests, called through PyTorch
CHIP=cpu python -m bench.bench_cpu --impl package pytorch                 # the race, with the whole call timed
```
