# All results

The short version is in the [README](README.md).

## RTX 5060 Laptop

Milliseconds of GPU time, lower is better. Median over three starts with 30 rounds each. v6 timed under two names differed by at most 2%.

| Texts at once | Tokens | Heads | v6 | v5 | FlashQLA | FLA | v6 vs v5 | v6 vs FlashQLA | v6 vs FLA |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1,024 | 16 | 0.133 | 0.146 | 0.183 | 0.217 | 1.10x | 1.38x | 1.63x |
| 1 | 1,024 | 32 | 0.255 | 0.265 | 0.295 | 0.514 | 1.04x | 1.16x | 2.01x |
| 1 | 4,096 | 16 | 0.508 | 0.636 | 0.763 | 1.167 | 1.25x | 1.50x | 2.30x |
| 1 | 4,096 | 32 | 1.017 | 1.114 | 1.215 | 2.405 | 1.10x | 1.20x | 2.37x |
| 1 | 16,384 | 16 | 2.010 | 2.639 | 3.127 | 4.818 | 1.31x | 1.56x | 2.40x |
| 1 | 16,384 | 32 | 3.992 | 4.574 | 4.838 | 9.635 | 1.15x | 1.21x | 2.41x |
| 1 | 32,768 | 16 | 4.064 | 5.468 | 6.262 | 9.834 | 1.35x | 1.54x | 2.42x |
| 1 | 32,768 | 32 | 8.076 | 9.558 | 9.838 | 19.543 | 1.18x | 1.22x | 2.42x |
| 4 | 4,096 | 16 | 2.124 | 2.067 | 2.236 | 4.783 | 0.97x | 1.05x | 2.25x |
| 4 | 4,096 | 32 | 4.176 | 4.024 | 4.344 | 9.613 | 0.96x | 1.04x | 2.30x |
| 16 | 1,024 | 16 | 2.167 | 2.010 | 2.286 | 4.855 | 0.93x | 1.06x | 2.24x |
| 16 | 1,024 | 32 | 4.337 | 4.000 | 4.484 | 9.744 | 0.92x | 1.03x | 2.25x |

- **On average v6 is 1.23x as fast as FlashQLA** and 1.10x as fast as v5.
- **With 4 or 16 texts v6 is 4 to 8% slower than v5.** v6 gains by doing two steps at once, and with that many heads the GPU is busy anyway. So the [PyTorch function](../agentic_kernels/) uses v6 up to 48 heads over
  all texts, and v5 above that. If you use the files directly, choose the same way.
- **Who made it:** the idea and nearly all of the code come from [an agent in one round of the loop](runs/questions/). Its version relied on the GPU starting blocks in order, which CUDA doesn't promise. We changed that by hand. It costs a
  few percent, and [now no block can wait forever, as long as the GPU keeps running the blocks it has started](LOG.md#v6-both-steps-at-once).
- Raw numbers: `results/rtx5060-laptop-v6.json`. FLA is flash-linear-attention's own Triton kernels.

### v5's first race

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

### Called from PyTorch

Our function from [agentic_kernels](../agentic_kernels/), with the whole call timed from Python until the GPU is done. It uses v6 up to 48 heads over all texts, and v5 above that. The other tables count only the GPU's own time. "As in a model" means the
way Qwen3-Next calls this step: keys and queries aren't scaled to length 1 yet, and there are always 16 heads of them, which 32 heads of values share. Each function gets them like that and prepares them itself. Milliseconds, median of three
starts with 25 rounds each.

| Texts at once | Tokens | Heads | Ours, as in a model | FlashQLA | FLA | Ours compared with FlashQLA | The same with prepared inputs |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1,024 | 16 | 0.20 | 0.37 | 0.50 | 1.87x | 1.39x |
| 1 | 1,024 | 32 | 0.31 | 0.45 | 0.67 | 1.46x | 1.16x |
| 1 | 4,096 | 16 | 0.53 | 0.85 | 1.23 | 1.58x | 1.39x |
| 1 | 4,096 | 32 | 0.94 | 1.17 | 1.98 | 1.24x | 1.15x |
| 1 | 16,384 | 16 | 1.74 | 3.14 | 4.64 | 1.80x | 1.48x |
| 1 | 16,384 | 32 | 3.36 | 4.51 | 8.17 | 1.34x | 1.19x |
| 1 | 32,768 | 16 | 3.30 | 6.27 | 9.45 | 1.90x | 1.52x |
| 1 | 32,768 | 32 | 6.58 | 8.78 | 15.74 | 1.33x | 1.19x |
| 4 | 4,096 | 16 | 1.71 | 2.40 | 4.62 | 1.40x | 0.99x |
| 4 | 4,096 | 32 | 2.96 | 3.94 | 7.57 | 1.33x | 1.02x |
| 16 | 1,024 | 16 | 1.68 | 2.45 | 4.68 | 1.46x | 1.06x |
| 16 | 1,024 | 32 | 2.93 | 4.08 | 7.67 | 1.39x | 1.05x |

- **As in a model: 1.50x** FlashQLA on average and 2.5x FLA, and faster at all 12 sizes. Ours doesn't write scaled keys to memory. It works the scale into numbers that it multiplies by anyway.
- **With prepared inputs: 1.20x** FlashQLA on average, and level with 4 texts of 4,096 tokens. 2.4x FLA.

A whole model with the layer sizes of Qwen3.5-0.8B and random weights, reading one text ([script](bench/qwen_model.py)):

| Tokens | Ours | FlashQLA | FLA | Ours compared with FlashQLA |
|---:|---:|---:|---:|---:|
| 1,024 | 61 ms | 63 ms | 65 ms | 1.03x |
| 4,096 | 263 ms | 271 ms | 277 ms | 1.03x |
| 16,384 | 1,343 ms | 1,362 ms | 1,378 ms | 1.01x |

So a whole model gains 1 to 3%. [This step is only a small part of its time.](LOG.md#would-a-faster-kernel-help-a-whole-model) Raw numbers: `results/rtx5060-laptop-from-pytorch.json`.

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
  32 heads. v5 needs 168. That likely lets three blocks fit on each SM instead of two. v6 uses 16-bit math everywhere.

Machine: RTX 5060 Laptop (8 GB), plugged in, also driving the display. WSL2, driver 617.71, PyTorch
2.16.0+cu132, CUDA 13.2, Triton 3.9.0, TileLang 0.1.16, FlashQLA 0.1.4, flash-linear-attention `5f3f99b`. Every
timing and the exact commands are in [results/](results/).
