# Gated DeltaNet, written by an AI agent

Normal attention keeps every past token in memory. Gated DeltaNet, used in Qwen3-Next, keeps one fixed-size
memory instead. This is a CUDA kernel for it, written from scratch by Claude Code. On a laptop RTX 5060 it's 1.2
to 2.3x faster than flash-linear-attention's own kernels, and level with or slightly ahead of FlashQLA, the
fastest public one I found.

![Speed compared with the public kernels](results/chart.svg)

| Compared with | Faster | About the same (within 3%) | Slower |
|---|---:|---:|---:|
| flash-linear-attention's own kernels | 12 | 0 | 0 |
| FlashQLA, by the Qwen team | 8 | 3 | 1 |

The lead over FlashQLA is 8% at most, and in two shorter runs the two were level.

## The idea

**The problem.** To write the next word, normal attention looks back at every earlier one. So its memory, the KV
cache, grows with every token:

```
Normal attention:   [1] [2] [3] [4] [5] [6] ...   one entry per token, forever
Gated DeltaNet:     [ one 128 × 128 table ]       same size after 10 tokens or 10 million
```

With 32 heads and 32,768 tokens, the cache for one layer takes 512 MB. This table takes 2 MB. The price is that
recall is less exact, because everything has to share the same table.

**What happens for each token:**

1. **Forget a little.** Multiply the whole table by a number just below 1.
2. **Check.** Look up this token's key. What does the table say now, and how wrong is it?
3. **Correct.** Write only the difference. That's the "delta" in the name.
4. **Read.** Look up this token's query. That's the output.

**Why it's hard on a GPU.** Each token needs the table the last one left behind, so it looks like a job for one
worker at a time. GPUs are only fast when thousands of things happen at once.

**The way around it.** Take 32 tokens together. How they affect *each other* can be worked out without the
table, so that part runs for all chunks at the same time:

```
Step 1, all chunks at once:    [chunk 1]  [chunk 2]  [chunk 3]  [chunk 4]
                                   ↓          ↓          ↓          ↓
Step 2, one after another:     table  →   table  →   table  →   table  →  final table
                                   ↓          ↓          ↓          ↓
                                output     output     output     output
```

Step 2 still goes in order, but each stop is now a few big matrix multiplies, which GPUs are built for. The
method isn't new: it's how the public kernels work too.

**What made ours fast,** from [LOG.md](LOG.md):
- Move as much work as possible from step 2 into step 1.
- Load the next chunk while working on this one.
- Use smaller chunks (32 tokens, not 64), so two chunks fit in the GPU's 48 KB of fast memory.

## Try it

You need Linux or WSL2 and an NVIDIA GPU.

```
pip install numpy pytest "nvidia-cuda-nvcc==13.2.*" "nvidia-nvvm==13.2.*"
pip install torch --index-url https://download.pytorch.org/whl/cu132
python -m pytest
```

To race the public kernels too:

```
pip install triton einops transformers flash-qla
pip install git+https://github.com/fla-org/flash-linear-attention
FLA_FLASH_QLA=0 python -m bench.bench
```

## How it was measured

- All kernels get the same random inputs and take turns in random order: 12 sizes, from 1,024 to 32,768 tokens.
- The numbers are medians of 30 rounds, and count only the GPU's own time.
- Our kernels have to pass every test against an exact answer, worked out one token at a time in 64 bits.

Every number is in [RESULTS.md](RESULTS.md).

## Where it's slower, and what it can't do

- 5% slower than FlashQLA in the largest single-text test (32,768 tokens, 32 heads).
- It only runs the model forward, and all texts in a batch must be equally long. The public kernels also do
  training and mixed lengths.
- Head size 128 only, with BF16 inputs.
- Tuned and measured on one laptop. FlashQLA is also built for much bigger GPUs, where this could look different.
- Random inputs, one layer at a time. I haven't timed a whole model.

## Files

| | |
|---|---|
| `gdn/reference.py` | The exact method in about 10 lines. Read this first |
| `kernels/nvidia/v4_wide_slices.cu` | The best kernel, with the math explained at the top |
| `RESULTS.md` | Every number, with the machine and settings |
| `LOG.md` | Every attempt, including what didn't help |
| `tests/`, `bench/` | Correctness and timing |

## Learned from

[Gated Delta Networks](https://arxiv.org/abs/2412.06464),
[flash-linear-attention](https://github.com/fla-org/flash-linear-attention) and
[FlashQLA](https://github.com/QwenLM/FlashQLA). The kernel here was written from scratch.

Apache-2.0.
