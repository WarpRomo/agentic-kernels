# Flash Attention, written by an AI agent

A Flash Attention kernel in CUDA, written and tuned by Claude Code, raced against the two fast
versions built into PyTorch.

**Result on an RTX 5060 Laptop GPU:** it keeps up with both. Counting only gaps above 2%,
across 20 cases:

| Compared with | Ours is faster | About the same | Ours is slower |
|---|---:|---:|---:|
| PyTorch's Flash Attention backend | 9 | 9 | 2 |
| PyTorch's cuDNN backend | 10 | 7 | 3 |

It's about 16x faster than attention without a fused kernel (2,048 tokens or more, no mask).
PyTorch's kernels already run at about 90% of what this GPU can do, so nobody can win by much here.

## The idea

Attention is two matrix multiplies with a softmax in between. Flash Attention does it in small
tiles so that nothing big is ever written to GPU memory.

The softmax needs each row's largest score, but tiles arrive one at a time. So the usual
kernel tracks the largest score so far and rescales its running answer after every tile.

**Ours guesses instead.** It takes the largest of the first 16 scores and keeps using it. That's
safe because the value cancels out at the end. It only has to be close enough that `exp()`
doesn't overflow. If the running numbers get too big, it corrects the guess, and that's rare.

This saves work and also registers, a GPU thread's private memory. With fewer registers, more
threads fit on the chip at once.

I haven't seen this in the kernels I read, but I haven't searched for it thoroughly either.

## Results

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
`results/`.

## What it can't do

- Head sizes 64 and 128 only, in BF16 or FP16. No dropout, padding mask or gradients.
- Tuned and measured on one GPU. A bigger one will want other block sizes.
- Random inputs, one layer at a time. I haven't timed a whole model.

## Try it

You need Linux or WSL2 and an NVIDIA GPU.

```
pip install numpy pytest "nvidia-cuda-nvcc==13.2.*" "nvidia-nvvm==13.2.*"
pip install torch --index-url https://download.pytorch.org/whl/cu132
python -m pytest
python -m bench.bench
```

## Files

| | |
|---|---|
| `kernels/nvidia/v3_less_waiting.cu` | The best kernel |
| `kernels/nvidia/v1_textbook.cu` | The usual method. Read this first |
| `LOG.md` | Every attempt, including what failed |
| `attention/reference.py` | The exact answer in 64-bit floats |
| `tests/`, `bench/` | Correctness and timing |

**Adding a chip:** put its kernels in `kernels/<chip>/`, with the same inputs and outputs. The
reference and the tests stay the same.

## Learned from

[Flash Attention](https://arxiv.org/abs/2205.14135),
[flash-attention-minimal](https://github.com/tspeterkim/flash-attention-minimal), and Gau Nernst's
[write-up for the RTX 5090](https://gau-nernst.github.io/fa-5090), which showed how much bank
conflicts and prefetching matter. The code here was written from scratch.

Apache-2.0.
