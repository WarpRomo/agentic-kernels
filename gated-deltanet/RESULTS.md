# All results

The short version is in the [README](README.md).

## RTX 5060 Laptop

Milliseconds, lower is better. Median of 30 rounds. "About the same" means within 3%, because v4
timed under two names once differed by up to 3.0%. For v5 it was at most 1.9%.

| Texts at once | Tokens | Heads | v5 (loop) | v4 (by hand) | FlashQLA | FLA | v5 vs FlashQLA | v5 vs FLA |
|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1 | 1,024 | 16 | 0.148 | 0.173 | 0.183 | 0.215 | 1.24x faster | 1.46x faster |
| 1 | 1,024 | 32 | 0.259 | 0.270 | 0.286 | 0.511 | 1.11x faster | 1.98x faster |
| 1 | 4,096 | 16 | 0.614 | 0.681 | 0.725 | 1.160 | 1.18x faster | 1.89x faster |
| 1 | 4,096 | 32 | 1.085 | 1.141 | 1.171 | 2.407 | 1.08x faster | 2.22x faster |
| 1 | 16,384 | 16 | 2.611 | 2.890 | 3.025 | 4.816 | 1.16x faster | 1.84x faster |
| 1 | 16,384 | 32 | 4.522 | 4.740 | 4.696 | 9.652 | 1.04x faster | 2.13x faster |
| 1 | 32,768 | 16 | 5.503 | 5.937 | 6.225 | 9.803 | 1.13x faster | 1.78x faster |
| 1 | 32,768 | 32 | 9.300 | 9.699 | 9.465 | 19.572 | about the same | 2.10x faster |
| 4 | 4,096 | 16 | 2.006 | 2.067 | 2.148 | 4.996 | 1.07x faster | 2.49x faster |
| 4 | 4,096 | 32 | 4.074 | 4.185 | 4.367 | 9.764 | 1.07x faster | 2.40x faster |
| 16 | 1,024 | 16 | 1.993 | 2.113 | 2.289 | 4.874 | 1.15x faster | 2.44x faster |
| 16 | 1,024 | 32 | 4.043 | 4.252 | 4.594 | 9.890 | 1.14x faster | 2.45x faster |

- **Repeated races:** on average v5 is 11% faster than FlashQLA. The table shows the first race. A second one in the same setup,
  after a restart, gave nearly the same (2 to 24%, average 12%). A fresh install gave slightly more (5 to 26%, average 13%), with the same
  versions. All of them are in [results/](results/), under `rtx5060-laptop-v5`.
- **FLA** is flash-linear-attention's own Triton kernels. If FlashQLA is installed, FLA uses it by default, so that
  was switched off here.
- **v4 on its own** was about level with FlashQLA: 5% slower to 8% faster in its first full race (`results/rtx5060-laptop.json`).
- **Only GPU work is timed.** The public kernels are several launches from Python. A dummy job runs first, so all
  launches are already waiting in line and Python's own time doesn't count.
- **Heat:** the GPU was at 81 to 91 °C and had lowered its clocks. The kernels take turns in random order, so this
  affects them all alike.
- **v5 has two versions of its math** and picks one by how busy the GPU is. Each passes the full test suite on its own.
- **Accuracy:** all of them are 0.32 to 0.36% off the exact answer. With the same key repeated 256
  times, the other two were about 0.8% off, and v4 and v5 stayed under the test's 0.6% limit.
- **Memory that fades fast** (`results/rtx5060-laptop-short-memory.json`): FlashQLA can split a text into parts
  when the memory fades fast. That didn't change the picture: v4 was 1 to 7% faster in three tests. v5 wasn't tried there.
- **One failure outside ours:** FlashQLA couldn't build a kernel for 3 texts of 130 tokens with 5 heads.

### Where v5's lead comes from

FlashQLA didn't get slower: within a few percent, it took the same time in every race. The lead is two smaller ones multiplied:

| | Average | Range |
|---|---:|---:|
| v4 vs FlashQLA | 4% faster | 2% slower to 8% faster |
| v5 vs v4 | 7% faster | 3 to 17% faster |
| **v5 vs FlashQLA** | **11% faster** | **2 to 24% faster** |

v5 with its 16-bit math switched off or always on, compared with v4 (`rtx5060-laptop-v5-parts.json`):

| | v5, 16-bit off | v5 as it is | v5, 16-bit always |
|---|---:|---:|---:|
| 1 text, 16 heads | 0 to 3% faster | 13 to 18% faster | 12 to 18% faster |
| 1 text, 32 heads | 4 to 6% faster | 4 to 7% faster | **23 to 27% faster** |
| 4 or 16 texts | 3 to 5% faster | 3 to 6% faster | **10 to 13% faster** |

- **Keeping the table in registers** gives a few percent everywhere.
- **16-bit math** gives the rest, but v5 only uses it with 16 heads and one text. That's where its biggest leads are.
- **v5 switches it off too early.** The agent decided that from an earlier version, which needed 171 registers per thread and was slow with
  32 heads. v5 needs 168. That likely lets three blocks fit on each SM instead of two. So there's more speed left here, but it hasn't had
  a full race against every rival yet.

Machine: RTX 5060 Laptop (8 GB), plugged in, also driving the display. WSL2, driver 617.71, PyTorch
2.16.0+cu132, CUDA 13.2, Triton 3.9.0, TileLang 0.1.16, FlashQLA 0.1.4, flash-linear-attention `5f3f99b`. Every
timing and the exact commands are in [results/](results/).
