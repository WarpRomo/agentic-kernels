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
- **Speed limit:** the matrix units alone reach 37.3 TFLOPS. Ours reaches 34.3 at 4,096 tokens
  with head size 64.
- **Accuracy:** checked against 64-bit math. Ours has 2 to 7% more rounding error than PyTorch's
  Flash backend, because the largest weight is no longer exactly 1.
- **FP16, and scores that keep growing** (the worst case for guessing): about the same picture.
- **Heat:** the GPU ran at 56 to 88 °C and its memory clock dropped partway. The kernels take turns
  in random order, so this affects them all alike.

Machine: RTX 5060 Laptop (8 GB), plugged in, also driving the display. WSL2, driver 617.71,
PyTorch 2.16.0+cu132, CUDA 13.2. Every timing, the versions and the exact commands are in
[results/](results/).

## Intel laptop GPU

Milliseconds, lower is better. Median of 12 rounds, FP16, same shapes and inputs as above.

| Tokens | Head size | Causal | v3 (loop) | v2 (by hand) | PyTorch | v3 vs PyTorch |
|---:|---:|---|---:|---:|---:|---|
| 512 | 64 | no | 3.6 | 5.1 | 7.2 | 1.99x faster |
| 1,024 | 64 | no | 13.1 | 16.3 | 25.8 | 1.97x faster |
| 2,048 | 64 | no | 50.3 | 57.0 | 99.4 | 1.98x faster |
| 4,096 | 64 | no | 199.3 | 227.5 | 394.4 | 1.98x faster |
| 512 | 64 | yes | 2.0 | 3.4 | 4.0 | 1.95x faster |
| 1,024 | 64 | yes | 6.9 | 9.8 | 14.2 | 2.04x faster |
| 2,048 | 64 | yes | 25.6 | 31.0 | 53.0 | 2.07x faster |
| 4,096 | 64 | yes | 98.5 | 110.7 | 202.4 | 2.06x faster |
| 512 | 128 | no | 3.8 | 7.0 | 4.8 | 1.26x faster |
| 1,024 | 128 | no | 13.5 | 20.4 | 18.1 | 1.34x faster |
| 2,048 | 128 | no | 51.5 | 74.1 | 69.8 | 1.36x faster |
| 4,096 | 128 | no | 204.8 | 286.3 | 280.0 | 1.37x faster |
| 512 | 128 | yes | 2.2 | 4.5 | 3.0 | 1.38x faster |
| 1,024 | 128 | yes | 7.2 | 12.6 | 10.7 | 1.48x faster |
| 2,048 | 128 | yes | 26.2 | 35.0 | 39.2 | 1.50x faster |
| 4,096 | 128 | yes | 101.2 | 121.1 | 149.8 | 1.48x faster |

- **Noise:** v3 timed under two names differed by at most 1.3%.
- **v2** had lost to PyTorch in 4 of these tests, by up to 38% (`results/intel-laptop-gpu.json`).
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
| The way of working: test, measure, change one thing | Block sizes: 5 or 7 rows instead of 64 or 128 |
