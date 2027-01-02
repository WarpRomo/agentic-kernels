# All results

The short version is in the [README](README.md).

## NVIDIA RTX 5060 Laptop

Milliseconds, lower is better. Median of 30 rounds, BF16, batch 1, 4,096 channels in total
(64 heads of 64, or 32 heads of 128), random inputs. The last two columns say how much longer PyTorch took, so a
minus means ours was slower.

| Tokens | Head size | Causal | Ours | Flash | cuDNN | vs Flash | vs cuDNN |
|---:|---:|---|---:|---:|---:|---:|---:|
| 512 | 64 | no | 0.136 | 0.135 | 0.146 | -1% | +7% |
| 1,024 | 64 | no | 0.522 | 0.531 | 0.567 | +2% | +8% |
| 2,048 | 64 | no | 2.039 | 2.058 | 2.081 | +1% | +2% |
| 4,096 | 64 | no | 8.007 | 8.046 | 8.028 | 0% | 0% |
| 8,192 | 64 | no | 31.894 | 32.068 | 31.554 | +1% | -1% |
| 512 | 64 | yes | 0.102 | 0.098 | 0.135 | -4% | +32% |
| 1,024 | 64 | yes | 0.325 | 0.317 | 0.391 | -2% | +20% |
| 2,048 | 64 | yes | 1.149 | 1.141 | 1.190 | -1% | +4% |
| 4,096 | 64 | yes | 4.274 | 4.254 | 4.397 | 0% | +3% |
| 8,192 | 64 | yes | 16.559 | 16.478 | 16.753 | 0% | +1% |
| 512 | 128 | no | 0.146 | 0.153 | 0.146 | +5% | 0% |
| 1,024 | 128 | no | 0.556 | 0.577 | 0.548 | +4% | -1% |
| 2,048 | 128 | no | 2.178 | 2.250 | 2.115 | +3% | -3% |
| 4,096 | 128 | no | 8.543 | 8.831 | 8.316 | +3% | -3% |
| 8,192 | 128 | no | 35.266 | 35.358 | 34.127 | 0% | -3% |
| 512 | 128 | yes | 0.100 | 0.117 | 0.114 | +17% | +14% |
| 1,024 | 128 | yes | 0.333 | 0.365 | 0.356 | +9% | +7% |
| 2,048 | 128 | yes | 1.194 | 1.267 | 1.220 | +6% | +2% |
| 4,096 | 128 | yes | 4.598 | 4.812 | 4.639 | +5% | +1% |
| 8,192 | 128 | yes | 17.868 | 18.700 | 17.911 | +5% | 0% |

- **Noise:** the same kernel timed under two names differed by at most 0.9%.
- **Speed limit:** the matrix units alone reach 37.3 TFLOPS ([bench/speed_limit.py](bench/speed_limit.py), one run, output not saved). Ours reaches 34.3 at 4,096 tokens
  with head size 64.
- **Accuracy:** checked against 64-bit math. Ours has 2 to 7% more rounding error than PyTorch's
  Flash backend, because the largest weight is no longer exactly 1. That's the typical error. The largest single error was up to 43% higher (4,096
  tokens, head size 64) and in other sizes lower.
- **FP16, and scores that keep growing** (the worst case for guessing): about the same picture.
- **Heat:** the GPU ran at 56 to 88 °C and its memory clock dropped partway. The kernels take turns
  in random order, so this affects them all alike.

Machine: RTX 5060 Laptop (8 GB), plugged in, also driving the display. WSL2, driver 617.71,
PyTorch 2.16.0+cu132, CUDA 13.2. Every timing, the versions and the exact commands are in
[results/](results/).

## Intel laptop GPU

Milliseconds, lower is better. Median of 12 rounds, FP16, same shapes and inputs as above.

| Tokens | Head size | Causal | v4 (long run) | v3 (loop) | PyTorch | v4 vs v3 | v4 vs PyTorch |
|---:|---:|---|---:|---:|---:|---|---|
| 512 | 64 | no | 3.61 | 3.60 | 7.22 | 1.00x | 2.00x faster |
| 1,024 | 64 | no | 13.5 | 13.2 | 25.7 | 0.98x | 1.90x faster |
| 2,048 | 64 | no | 51.6 | 50.4 | 99.6 | 0.98x | 1.93x faster |
| 4,096 | 64 | no | 202.4 | 199.9 | 391.5 | 0.99x | 1.93x faster |
| 512 | 64 | yes | 2.05 | 1.99 | 4.03 | 0.97x | 1.96x faster |
| 1,024 | 64 | yes | 7.18 | 6.95 | 14.1 | 0.97x | 1.96x faster |
| 2,048 | 64 | yes | 26.2 | 25.6 | 52.5 | 0.98x | 2.01x faster |
| 4,096 | 64 | yes | 99.8 | 98.4 | 202.2 | 0.99x | 2.03x faster |
| 512 | 128 | no | 3.77 | 3.79 | 4.85 | 1.00x | 1.29x faster |
| 1,024 | 128 | no | 13.6 | 13.5 | 18.0 | 0.99x | 1.32x faster |
| 2,048 | 128 | no | 51.4 | 51.4 | 69.7 | 1.00x | 1.36x faster |
| 4,096 | 128 | no | 199.1 | 199.5 | 275.3 | 1.00x | 1.38x faster |
| 512 | 128 | yes | 1.93 | 2.18 | 3.10 | 1.13x | 1.60x faster |
| 1,024 | 128 | yes | 6.64 | 7.15 | 10.5 | 1.08x | 1.58x faster |
| 2,048 | 128 | yes | 24.6 | 26.2 | 39.0 | 1.07x | 1.59x faster |
| 4,096 | 128 | yes | 94.4 | 101.1 | 149.7 | 1.07x | 1.59x faster |

- **v4 or v3?** v4 is 7 to 13% faster with a causal mask and 128 channels. With 64 channels v3 is up to 3% faster, and without a mask
  at 128 channels they are level. Over all 16 tests v4 comes out 1% ahead.
- **Noise:** v4 timed under two names differed by at most 0.3% in this race. In [a later one](results/intel-laptop-gpu-v4-fix.json) it was 11% at one size (512 tokens, head size 128) in every
  round, and at most 0.2% at the other 15. So a gap at a single size in a single start proves little.
- **The table is from before a small fix** to v4, for infinities in the last row. [It changed single sizes by about 2%](LOG.md#a-fault-that-every-test-missed).
- **v2**, written by hand, had lost to PyTorch in 4 of these tests, by up to 38% (`results/intel-laptop-gpu.json`). v3 against v2 is in
  `results/intel-laptop-gpu-v3.json`.
- **The rival** is what PyTorch uses for attention on Intel GPUs, built on Intel's oneDNN library. This
  laptop's chip isn't on PyTorch's list of tested hardware, so it may not be tuned for it.
- **Our times** include reordering K, which the kernel needs. Copies to and from the CPU aren't counted
  for either side.
- **Accuracy:** ours is closer to the 64-bit answer than PyTorch's.

Machine: Intel graphics in a Core Ultra 7 255HX (device 0x7d67, 64 execution units). WSL2, Intel compute runtime
26.44.40734.8, PyTorch 2.16.0+xpu.

### What moved over, and what didn't

| Carried over unchanged | Had to be redone |
|---|---|
| The exact reference and every test | The matrix multiply: this chip has no matrix units |
| Guessing the maximum | Memory handling: no shared tiles, and K is reordered first |
| The way of working: test, measure, change one thing | Block sizes: 5 to 10 rows instead of 64 or 128 |

### Called from PyTorch on the Intel GPU

Our kernels through [agentic_kernels](../agentic_kernels/), on PyTorch's own queue and tensors, so nothing is copied to or from the CPU. Milliseconds for the whole call. A model's q, k and v lie in memory in another
order than the kernel reads, so they are copied on the GPU first, and that is in the time. Median of three starts with 9 rounds each.

| Tokens | Head size | Causal | Ours, no copy needed | Ours, as in a model | PyTorch, as in a model | Ours compared with PyTorch |
|---:|---:|---|---:|---:|---:|---:|
| 512 | 64 | no | 3.71 | 4.17 | 7.18 | 1.72x |
| 1,024 | 64 | no | 13.2 | 14.2 | 25.9 | 1.83x |
| 2,048 | 64 | no | 49.0 | 51.0 | 100 | 1.96x |
| 4,096 | 64 | no | 190 | 193 | 393 | 2.03x |
| 512 | 64 | yes | 2.36 | 2.85 | 4.21 | 1.48x |
| 1,024 | 64 | yes | 7.49 | 8.43 | 14.5 | 1.72x |
| 2,048 | 64 | yes | 26.6 | 28.7 | 53.3 | 1.86x |
| 4,096 | 64 | yes | 99.5 | 103 | 203 | 1.96x |
| 512 | 128 | no | 4.06 | 4.47 | 5.23 | 1.17x |
| 1,024 | 128 | no | 14.6 | 15.5 | 19.3 | 1.25x |
| 2,048 | 128 | no | 54.6 | 56.6 | 73.3 | 1.30x |
| 4,096 | 128 | no | 214 | 217 | 288 | 1.32x |
| 512 | 128 | yes | 2.41 | 2.87 | 3.30 | 1.15x |
| 1,024 | 128 | yes | 7.41 | 8.34 | 10.8 | 1.30x |
| 2,048 | 128 | yes | 26.7 | 28.7 | 39.3 | 1.37x |
| 4,096 | 128 | yes | 101 | 105 | 150 | 1.43x |

- **On average 1.53x,** and faster at all 16 sizes. Without the copy it's 1.63x, and by the GPU's own clock v4 is 1.70x. The three starts were within 1% of each other.
- **How it's timed:** the clock stops when a value of the answer has been read back, for both sides. `torch.xpu.synchronize()` can't be used for that on this computer (WSL2): it often returned before the work was done, for PyTorch's own
  attention as well as for ours.
- **128 channels with a mask uses v3 here.** v4 is the faster one through OpenCL, but lost about 20% when PyTorch's queue ran it. v3 was 9 to 11% faster than that. We think v4 runs short of registers there, and didn't prove it.
- **A whole small model** ([the example](../agentic_kernels/example.py), 2,048 tokens) took 99 ms with ours and 115 ms with PyTorch's attention, in `float16`. That's **1.16x**. In `bfloat16` PyTorch took 115 ms too, in `float32` 251 ms. Three
  starts gave the same numbers within 1%.
- **Raw numbers:** `results/intel-laptop-gpu-from-pytorch.json`, `results/intel-laptop-gpu-whole-model.json`.

## CPU

Milliseconds, lower is better, on a Core Ultra 7 255HX with 20 threads. Median of 45 rounds from three starts, same shapes and inputs as above. The kernel and PyTorch ran in
separate programs that took turns. PyTorch got 32-bit inputs in one column and FP16 in the other, ours always FP16. The last column compares ours with the faster of the two.

| Tokens | Head size | Causal | v1 (loop) | PyTorch, 32-bit | PyTorch, FP16 | Ours compared with PyTorch |
|---:|---:|---|---:|---:|---:|---:|
| 512 | 64 | no | 3.21 | 4.73 | 4.67 | 1.46x |
| 1,024 | 64 | no | 12.6 | 18.4 | 19.0 | 1.46x |
| 2,048 | 64 | no | 50.3 | 73.4 | 72.5 | 1.44x |
| 4,096 | 64 | no | 207.6 | 295.5 | 286.1 | 1.38x |
| 512 | 64 | yes | 2.11 | 7.28 | 6.99 | 3.31x |
| 1,024 | 64 | yes | 7.77 | 17.2 | 17.1 | 2.20x |
| 2,048 | 64 | yes | 29.5 | 52.4 | 50.6 | 1.71x |
| 4,096 | 64 | yes | 113.9 | 182.3 | 175.4 | 1.54x |
| 512 | 128 | no | 3.66 | 7.60 | 7.12 | 1.94x |
| 1,024 | 128 | no | 14.4 | 20.7 | 21.0 | 1.44x |
| 2,048 | 128 | no | 54.9 | 75.3 | 75.1 | 1.37x |
| 4,096 | 128 | no | 218.4 | 283.1 | 282.7 | 1.29x |
| 512 | 128 | yes | 2.08 | 7.66 | 7.18 | 3.45x |
| 1,024 | 128 | yes | 7.74 | 17.3 | 17.0 | 2.19x |
| 2,048 | 128 | yes | 31.0 | 49.6 | 49.3 | 1.59x |
| 4,096 | 128 | yes | 122.4 | 169.6 | 173.2 | 1.39x |

- **On average 1.73x.**
- **Noise:** the same kernel timed under two names differed by at most 2.9%. Whole starts differ more: PyTorch's times by up to 35%, ours by up to 19%.
- **Comparing the fastest round of each** instead of the medians gives 1.74x, from 1.29 to 3.46x. In an earlier look at five sizes, whose times we didn't save, it was less: 1.2 to 2.4x.
- **The rival** is PyTorch 2.16.0's standard CPU build. Its build for Intel GPUs was about as fast on this processor, and 8, 12 or 18 threads didn't beat its best with 20.

### Called from PyTorch on the CPU

The same kernel through [agentic_kernels](../agentic_kernels/), with the whole call timed. A model's q, k and v lie in memory in another order than the kernel reads, so they are copied first, and that is
in the time. PyTorch gets the same layout, in `float32` or `float16`, whichever is faster. Median of three starts with 9 rounds each, every side in a program of its own.

| Tokens | Head size | Causal | Ours, no copy needed | Ours, as in a model | PyTorch, as in a model | Ours compared with PyTorch |
|---:|---:|---|---:|---:|---:|---:|
| 512 | 64 | no | 3.01 | 3.78 | 4.7 | 1.24x |
| 1,024 | 64 | no | 11.9 | 12.8 | 18.8 | 1.47x |
| 2,048 | 64 | no | 47.2 | 50.3 | 73.7 | 1.47x |
| 4,096 | 64 | no | 196 | 206 | 301 | 1.46x |
| 512 | 64 | yes | 2.11 | 2.64 | 7.34 | 2.78x |
| 1,024 | 64 | yes | 7.13 | 8.25 | 17.1 | 2.08x |
| 2,048 | 64 | yes | 26.8 | 30.1 | 52.3 | 1.74x |
| 4,096 | 64 | yes | 106 | 116 | 183 | 1.57x |
| 512 | 128 | no | 3.62 | 4.16 | 7.16 | 1.72x |
| 1,024 | 128 | no | 13.1 | 14.3 | 20.7 | 1.45x |
| 2,048 | 128 | no | 50.5 | 53.3 | 74.7 | 1.40x |
| 4,096 | 128 | no | 203 | 214 | 289 | 1.35x |
| 512 | 128 | yes | 2.14 | 2.65 | 7.09 | 2.68x |
| 1,024 | 128 | yes | 7.16 | 8.27 | 16.3 | 1.97x |
| 2,048 | 128 | yes | 28.8 | 30.9 | 48.4 | 1.57x |
| 4,096 | 128 | yes | 111 | 121 | 169 | 1.39x |

- **On average 1.66x,** and faster at all 16 sizes. Without the copy it's 1.80x. In this race the kernel alone was 1.84x, a little more than in the table above.
- **The call itself** costs less than 0.5 ms up to 2,048 tokens. The copy makes a call 12% slower on average.
- **Raw numbers:** `results/core-ultra-7-cpu-from-pytorch.json`.

### A whole small model on the CPU

[The example's model](../agentic_kernels/example.py): 4 layers, 768 wide, 12 heads, 2,048 tokens, random weights. Only the attention changes. Milliseconds for the whole model, nine starts of one program in which all four take turns.

| Start | `float32`, PyTorch | `bfloat16`, PyTorch | `float16`, PyTorch | `float16`, ours |
|---:|---:|---:|---:|---:|
| 1 | 240 | 231 | 233 | 231 |
| 2 | 146 | 122 | 128 | 111 |
| 3 | 154 | 122 | 134 | 124 |
| 4 | 262 | 223 | 238 | 241 |
| 5 | 146 | 119 | 129 | 112 |
| 6 | 269 | 232 | 238 | 245 |
| 7 | 162 | 140 | 142 | 126 |
| 8 | 170 | 148 | 149 | 132 |
| 9 | 160 | 134 | 137 | 120 |

- **Against the same model in `float16`: 1.08x** on average, 0.97 to 1.15x by start. The example alone, which runs only these two, gave 1.17x, 1.13x and 1.19x.
- **Against `float32`: 1.22x,** 1.04 to 1.33x.
- **Against `bfloat16`: 1.04x,** 0.93 to 1.12x. So changing a model from `bfloat16` to `float16` for this brings little. [In `bfloat16` itself](#bfloat16-on-the-cpu) ours gains more.
- **In three of the nine starts everything was slow,** and ours was no faster than PyTorch. We don't know why.
- **Raw numbers:** `results/core-ultra-7-cpu-whole-model.json`.

### `bfloat16` on the CPU

The same kernel, compiled to read and write `bfloat16`. Both sides get the same `bfloat16` inputs. Otherwise timed as [above](#called-from-pytorch-on-the-cpu).

| Tokens | Head size | Causal | Ours, no copy needed | Ours, as in a model | PyTorch, as in a model | Ours compared with PyTorch |
|---:|---:|---|---:|---:|---:|---:|
| 512 | 64 | no | 2.96 | 3.94 | 4.14 | 1.05x |
| 1,024 | 64 | no | 10.8 | 11.7 | 18.2 | 1.56x |
| 2,048 | 64 | no | 45.5 | 47.9 | 69.7 | 1.45x |
| 4,096 | 64 | no | 192 | 202 | 277 | 1.37x |
| 512 | 64 | yes | 2.11 | 2.62 | 6.23 | 2.38x |
| 1,024 | 64 | yes | 7.03 | 8.19 | 15.7 | 1.92x |
| 2,048 | 64 | yes | 26.8 | 29.4 | 48.7 | 1.66x |
| 4,096 | 64 | yes | 106 | 116 | 174 | 1.50x |
| 512 | 128 | no | 3.58 | 4.16 | 6.34 | 1.52x |
| 1,024 | 128 | no | 12.8 | 14.2 | 19.6 | 1.38x |
| 2,048 | 128 | no | 49.8 | 52.8 | 71.8 | 1.36x |
| 4,096 | 128 | no | 200 | 212 | 279 | 1.32x |
| 512 | 128 | yes | 2.13 | 2.68 | 6.72 | 2.51x |
| 1,024 | 128 | yes | 7.12 | 8.25 | 15.9 | 1.93x |
| 2,048 | 128 | yes | 28.1 | 30.4 | 48.0 | 1.58x |
| 4,096 | 128 | yes | 109 | 123 | 165 | 1.34x |

- **On average 1.58x,** and faster at all 16 sizes. Without the copy it's 1.72x.
- **The accuracy limits are the same, and they follow the type:** at most 1.5 times the typical error of 32-bit attention rounded to `bfloat16`. That type keeps three binary digits fewer than `float16`, so even a perfect answer is 8 times further off.

The whole small model, nine more starts, in which both types and both kinds of attention take turns. Milliseconds:

| Start | `bfloat16`, PyTorch | `bfloat16`, ours | `float16`, PyTorch | `float16`, ours |
|---:|---:|---:|---:|---:|
| 1 | 129 | 116 | 127 | 113 |
| 2 | 143 | 130 | 139 | 136 |
| 3 | 149 | 134 | 149 | 137 |
| 4 | 167 | 143 | 171 | 149 |
| 5 | 135 | 120 | 137 | 120 |
| 6 | 129 | 107 | 127 | 126 |
| 7 | 130 | 121 | 128 | 131 |
| 8 | 169 | 159 | 173 | 152 |
| 9 | 157 | 135 | 157 | 173 |

- **In `bfloat16`: 1.12x** on average, and faster in all nine starts, 1.06 to 1.21x.
- **In `float16`: 1.06x** in these starts, 0.91 to 1.15x. That fits the 1.08x above.
- **Raw numbers:** `results/core-ultra-7-cpu-bfloat16.json`.
