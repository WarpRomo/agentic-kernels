# Use the kernels from PyTorch

| Kernel | Runs on | Number type |
|---|---|---|
| [Flash Attention](#flash-attention) | a CPU | `bfloat16`, `float16` |
| | an Intel GPU | `float16` |
| [Gated DeltaNet](#gated-deltanet) | an NVIDIA GPU | `bfloat16` |
| | [an Intel NPU](#on-an-intel-npu), on Windows | `bfloat16`, `float16`, `float32` |

None of them can train a model, only run it.

```
git clone https://github.com/WarpRomo/agentic-kernels && cd agentic-kernels
pip install .                 # with an NVIDIA GPU: pip install ".[nvidia]"
```

It needs Linux (or WSL) and `g++`, except for the NPU. The first call compiles the kernel for your chip, which takes a few seconds.

- **CPU:** a processor with AVX2.
- **Intel GPU:** PyTorch from `https://download.pytorch.org/whl/xpu`, and Intel's [GPU runtime](https://github.com/intel/compute-runtime/releases) with its `intel-ocloc` package.
- **NVIDIA GPU:** one from 2020 or later. We only tested an RTX 5060.

## Flash Attention

```python
from agentic_kernels import flash_attention

with torch.inference_mode():
    y = flash_attention(q, k, v, is_causal=True)  # [batch, heads, length, 64 or 128]
```

It takes the same arguments as PyTorch's `scaled_dot_product_attention`, so in most models you only swap that one call. [The example](example.py)
does it in a small language model and times both:

```
python agentic_kernels/example.py cpu bfloat16
python agentic_kernels/example.py xpu              # on an Intel GPU, in float16
```

### Is it faster?

On a Core Ultra 7 255HX and its built-in GPU, with PyTorch 2.16:

| Ours compared with PyTorch's attention | CPU, `bfloat16` | CPU, `float16` | Intel GPU, `float16` |
|---|---:|---:|---:|
| The call alone, average over 16 sizes | **1.58x** (1.05 to 2.51x) | **1.66x** (1.24 to 2.78x) | **1.53x** (1.15 to 2.03x) |
| The example's whole model | **1.12x** (1.06 to 1.21x) | **1.07x** (0.91 to 1.15x) | **1.16x** |

Attention is only a part of a model's work, so a whole model gains less. On the CPU, in `bfloat16`, ours was faster in all nine starts of the model. In `float16` it was level or slower in 6 of 18.
All numbers: [CPU](../flash-attention/RESULTS.md#called-from-pytorch-on-the-cpu), [CPU in `bfloat16`](../flash-attention/RESULTS.md#bfloat16-on-the-cpu), [Intel GPU](../flash-attention/RESULTS.md#called-from-pytorch-on-the-intel-gpu).

**If you time it on an Intel GPU,** read a value of the answer back before you stop the clock, for example with `y[-1, -1, -1, -1].item()`. On our computer `torch.xpu.synchronize()` often returned too early, also for PyTorch's own attention.

**Under WSL2, copying a tensor to the Intel GPU sometimes stalled** for 20 seconds or more on our computer. It was PyTorch's own copy, and it happened without our kernel too.

### What it doesn't do

These raise a `ValueError` that says why. It never uses PyTorch's own attention instead without telling you.

- **Training.** It has no gradients. Call it under `torch.inference_mode()` or `torch.no_grad()`.
- **Other number types.** `float32` isn't supported, and on the Intel GPU `bfloat16` isn't either. It doesn't convert them for you: call `model.bfloat16()` or `model.half()` first.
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

### With torch.compile

It works inside a compiled model. On the Intel GPU we only tested that PyTorch can trace it, not with the code it generates. Inside, it is one step: the operator `torch.ops.agentic_kernels.flash_attention(q, k, v, is_causal)`.

## Gated DeltaNet

It takes the same arguments as `chunk_gated_delta_rule` from flash-linear-attention, and the same inputs as in Qwen3-Next and Qwen3.5. So in a model from `transformers` you swap one function:

```python
from transformers.models.qwen3_5 import modeling_qwen3_5
from agentic_kernels import gated_deltanet

modeling_qwen3_5.torch_chunk_gated_delta_rule = gated_deltanet
```

[The example](example_deltanet.py) does that with a small Qwen3.5: `pip install transformers`, then `python agentic_kernels/example_deltanet.py`.

**Is it faster?** On an RTX 5060 Laptop, timed from Python:

| Ours compared with | FlashQLA | flash-linear-attention's own kernels |
|---|---:|---:|
| The call alone, inputs as in Qwen3-Next, average over 12 sizes | **1.50x** (1.24 to 1.90x) | 2.5x |
| A whole model with Qwen3.5-0.8B's layer sizes, reading a text | **1.02x** (1.01 to 1.03x) | 1.05x |

This step is only a small part of such a model's time, so the whole model gains little. It picks the faster of our two kernels by the number of heads in the batch. [All numbers](../gated-deltanet/RESULTS.md#called-from-pytorch)

**What it doesn't do.** These raise a `ValueError` that says why:

- **Training.** Call it under `torch.inference_mode()` or `torch.no_grad()`.
- **Texts of different lengths** in one batch (`cu_seqlens`), and the other extra options of flash-linear-attention's function.
- **Other sizes of a head** than 128 channels, and other number types: `g` has to be `float32`, the other inputs `bfloat16`.

Options it doesn't know are ignored, as flash-linear-attention does it, because `transformers` passes some that are meant for other parts of a model. Keys and queries longer than about 10¹⁹ give wrong answers.

Writing one token at a time goes through another function in `transformers`, which ours doesn't replace.

`gated_deltanet` works inside a model compiled with `torch.compile`. `gated_deltanet_fits(q, k, v, g, beta)` says beforehand if it can take these tensors.

### On an Intel NPU

On Windows, with `pip install ".[npu]"`:

```python
from agentic_kernels import gated_deltanet_npu

with torch.inference_mode():
    out, state = gated_deltanet_npu(q, k, v, g, beta, output_final_state=True, use_qk_l2norm_in_kernel=True)
```

It takes the same arguments as `gated_deltanet`, with tensors on the CPU, and gives the answers back there. We tested it on one chip, the NPU 3720 in a Core Ultra 7 255HX.

- **Don't expect it to be the fastest.** On our laptop, the processor's CPU cores and its built-in GPU did this step faster with OpenVINO. [The numbers](../gated-deltanet/kernels/npu-graph/#is-it-worth-using)
- **The first call is slow,** because OpenVINO compiles the graphs then. They're kept until the program ends.
- **This NPU only has 16-bit numbers,** and turns everything below 0.00006 into 0. So each channel of `v` and the state is brought to a good size first. If values within one channel are more than about 10,000x apart, the small ones get lost.
- **No gradients,** no texts of different lengths in one batch, and only heads of 128 channels. It says so if you try.

## Test it

```
python -m pytest agentic_kernels                                          # these functions, on every chip that is there
cd flash-attention && CHIP=cpu python -m pytest tests --impl package      # the kernel's exact tests, called through PyTorch
CHIP=cpu python -m bench.bench_cpu --impl package pytorch                 # the race, with the whole call timed
CHIP=cpu TYPE=bf16 python -m pytest tests --impl package                  # the same kernel in bfloat16
CHIP=cpu TYPE=bf16 python -m bench.bench_cpu --impl package pytorch-bf16
CHIP=intel python -m bench.bench_intel --impl package pytorch-call        # the same on an Intel GPU
cd ../gated-deltanet && python -m pytest --impl package                   # Gated DeltaNet's exact tests
python -m bench.bench_calls --model                                       # its race, which needs the public kernels
```
