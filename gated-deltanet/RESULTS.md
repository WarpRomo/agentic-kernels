# All results

The short version is in the [README](README.md).

## RTX 5060 Laptop

Milliseconds, lower is better. Median of 30 rounds. "About the same" means within 3%, because the same kernel
timed under two names differed by up to 3.0%.

| Texts at once | Tokens | Heads | Ours | FlashQLA | FLA | vs FlashQLA | vs FLA |
|---:|---:|---:|---:|---:|---:|---|---|
| 1 | 1,024 | 16 | 0.177 | 0.184 | 0.218 | 1.04x faster | 1.23x faster |
| 1 | 1,024 | 32 | 0.276 | 0.292 | 0.511 | 1.06x faster | 1.85x faster |
| 1 | 4,096 | 16 | 0.691 | 0.732 | 1.160 | 1.06x faster | 1.68x faster |
| 1 | 4,096 | 32 | 1.140 | 1.164 | 2.406 | about the same | 2.11x faster |
| 1 | 16,384 | 16 | 2.911 | 3.060 | 4.833 | 1.05x faster | 1.66x faster |
| 1 | 16,384 | 32 | 4.738 | 4.794 | 9.833 | about the same | 2.08x faster |
| 1 | 32,768 | 16 | 6.142 | 6.278 | 10.038 | about the same | 1.63x faster |
| 1 | 32,768 | 32 | 10.132 | 9.691 | 19.848 | 5% slower | 1.96x faster |
| 4 | 4,096 | 16 | 2.121 | 2.239 | 4.802 | 1.06x faster | 2.26x faster |
| 4 | 4,096 | 32 | 4.154 | 4.439 | 9.722 | 1.07x faster | 2.34x faster |
| 16 | 1,024 | 16 | 2.122 | 2.299 | 4.896 | 1.08x faster | 2.31x faster |
| 16 | 1,024 | 32 | 4.546 | 4.774 | 10.211 | 1.05x faster | 2.25x faster |

- **FLA** is flash-linear-attention's own Triton kernels. If FlashQLA is installed, FLA uses it by default, so that
  was switched off here.
- **How sure is the lead over FlashQLA?** Not very. In two shorter runs (5 and 9 rounds) the two were level.
- **Only GPU work is timed.** The public kernels are several launches from Python. A dummy job runs first, so all
  launches are already waiting in line and Python's own time doesn't count.
- **Heat:** the GPU was at 81 to 91 °C and had lowered its clocks. The kernels take turns in random order, so this
  affects them all alike.
- **Accuracy:** all three are about 0.34 to 0.36% off the exact answer. With the same key repeated 256
  times, the other two were about 0.8% off, and ours stayed under the test's 0.6% limit.
- **Memory that fades fast** (`results/rtx5060-laptop-short-memory.json`): FlashQLA can split a text into parts
  when the memory fades fast. That didn't change the picture: ours was 1 to 7% faster in three tests.
- **One failure outside ours:** FlashQLA couldn't build a kernel for 3 texts of 130 tokens with 5 heads.

Machine: RTX 5060 Laptop (8 GB), plugged in, also driving the display. WSL2, driver 617.71, PyTorch
2.16.0+cu132, CUDA 13.2, Triton 3.9.0, TileLang 0.1.16, FlashQLA 0.1.4, flash-linear-attention `5f3f99b`. Every
timing and the exact commands are in [results/](results/).
