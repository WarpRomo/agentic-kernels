# Gated DeltaNet, written by AI agents

Normal attention keeps every past token in memory. Gated DeltaNet, used in Qwen3-Next and Qwen3.5, keeps one fixed-size
memory instead. This is a CUDA kernel for it, built by AI agents. On a laptop RTX 5060 it's 1.6 to 2.4x as fast as
flash-linear-attention's own kernels. Against FlashQLA, the fastest public one found, it's 1.23x as fast on average (1.03 to 1.56x).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/chart-dark.svg">
  <img alt="Speed compared with the public kernels" src="results/chart-light.svg" width="600">
</picture>

| Compared with | Faster | About the same (within 3%) | Slower |
|---|---:|---:|---:|
| flash-linear-attention's own kernels | 12 | 0 | 0 |
| FlashQLA, by the Qwen team | 12 | 0 | 0 |

## How the agents built it

| Versions | Written by | Result |
|---|---|---|
| v1 to v4 | Claude Code, directly in one session | v4 is about level with FlashQLA |
| v5 | [The agent loop](../loop/): three agents, two rounds, 24 attempts | 3 to 17% faster than v4 in all 12 tests |
| **v6, the best for up to 48 heads at once** | The agent loop: one agent, [one round, 4 attempts](runs/questions/). One part [changed by hand](LOG.md#v6-both-steps-at-once) | 4 to 35% faster than v5 with one text, 4 to 8% slower with 4 or 16 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="runs/first/attempts-dark.svg">
  <img alt="Speed of every attempt, compared with v4" src="runs/first/attempts-light.svg" width="600">
</picture>

The picture shows the 24 attempts for v5. Most ideas didn't work: 5 attempts failed the tests and 13 were slower than v4. The ones that did:
- **Keep the memory table in registers** the whole time (round 1).
- **Use faster 16-bit math when the GPU isn't full** (round 2, built on the first).
- **Run both steps at the same time** (v6), so that the second doesn't wait for the first.

[Every attempt, with its idea and code](runs/first/), is saved.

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
- Keep the table in registers, so it never has to be written out and read back.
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

**To call it from PyTorch:** [agentic_kernels](../agentic_kernels/#gated-deltanet) has it as a function with the same arguments as flash-linear-attention's.

## How it was measured

- All kernels get the same random inputs and take turns in random order: 12 sizes, from 1,024 to 32,768 tokens.
- The numbers are medians of 30 rounds, and count only the GPU's own time.
- Our kernels have to pass every test against an exact answer, worked out one token at a time in 64 bits.

Every number is in [RESULTS.md](RESULTS.md).

## Where it's slower, and what it can't do

- With 4 or 16 texts at once, the lead over FlashQLA shrinks to 3 to 5%, and v5 is the faster of ours.
- It only runs the model forward, and all texts in a batch must be equally long. The public kernels also do
  training and mixed lengths.
- Head size 128 only, with BF16 inputs.
- Tuned and measured on one laptop. FlashQLA is also built for much bigger GPUs, where this could look different.
- Random inputs, and mostly one layer at a time. A [whole model](RESULTS.md#called-from-pytorch) got only 1 to 3% faster than with FlashQLA.

## On an Intel NPU

There are two kinds: [graphs for OpenVINO](kernels/npu-graph/), which can use the NPU's matrix hardware, and [C kernels](kernels/npu/), which only reach its small cores. Our best graph is
4.5 to 10x faster than our best C kernel, which the agent loop wrote.

## Files

| | |
|---|---|
| `gdn/reference.py` | The exact method in about 10 lines. Read this first |
| `kernels/nvidia/v4_wide_slices.cu` | The best kernel written by hand, simpler to read. The math is at the top |
| `kernels/nvidia/v6_one_launch.cu` | The best kernel for up to 48 heads at once, from the agent loop |
| `kernels/nvidia/v5_agent_loop.cu` | The best kernel for more, from the agent loop |
| `runs/first/`, `runs/questions/` | Everything the agents tried |
| `RESULTS.md` | Every number, with the machine and settings |
| `LOG.md` | Every attempt, including what didn't help |
| `tests/`, `bench/` | Correctness and timing |

## Learned from

[Gated Delta Networks](https://arxiv.org/abs/2412.06464),
[flash-linear-attention](https://github.com/fla-org/flash-linear-attention) and
[FlashQLA](https://github.com/QwenLM/FlashQLA). The kernels here were written from scratch. Both public kernels are
MIT-licensed, and are only installed for the race, not copied. For the race on the NPU we translated
[llama.cpp's graph](bench/npu/rivals/llamacpp.py) to Python, also under MIT.

[Apache-2.0](../LICENSE).
