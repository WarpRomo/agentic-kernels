# Gated DeltaNet on Intel's NPU, as OpenVINO graphs

[The C kernels](../npu/) reach only the NPU's four small programmable cores. These files describe the same math as an OpenVINO graph
instead, so that it can use the NPU's matrix hardware too. Each file builds one graph, and `gdn/graph_server.py` runs it.

- **[v0_plain.py](v0_plain.py):** the formula as it stands, one token after the other. The loop's agents start here.
- **[v1_blocks.py](v1_blocks.py):** blocks of 128 tokens, up to eight of them in one graph. Written by Claude Code directly, not by the loop.

Milliseconds, median of 9 rounds, copies included:

| Tokens, heads | v0 | [The best agent's graph](../../runs/npu-graph/) | v1 | [Our best C kernel](../npu/v2_agents.c) |
|---|---:|---:|---:|---:|
| 128, 4 | 24.5 | 1.22 | **1.20** | 5.4 |
| 256, 8 | 69.0 | 4.12 | **3.27** | 22.2 |
| 384, 1 | 29.4 | 1.81 | **1.60** | 16.3 |
| 512, 32 | 420 | 30.4 | **28.6** | 179 |
| 1,024, 4 | 198 | 7.56 | **7.42** | 44.6 |
| 1,024, 16 | 414 | 30.0 | **25.8** | 175 |
| 2,048, 12 | 773 | 44.9 | **39.9** | 265 |

- v1 timed under two names differed by up to 6% at single sizes and by 0.6% on average, so gaps of a few percent don't count. [All numbers](../../results/npu-graph.json).
- v1 is 4.5 to 10x faster than the C kernel. Both are timed for the same work, from arrays in Windows' memory to arrays there. Compiling the graph isn't timed, and neither is putting the C kernel's inputs in order. The 10x is at 1 head,
  where the C kernel uses only one of the four small cores.
- In the same race, v1's answers were 0.07% off at 1,024 tokens and 16 heads, and the agent's 0.5%. The tests allow 0.6%.
- **Very small values are lost.** `exp` gives 0 for every result below 0.00006 on this NPU, where 16-bit numbers could still hold smaller ones, and other steps seem to do the same. With values 10,000x smaller than in our tests, our
  block graph's answers were more than 50% off.
- Random inputs, one layer, one laptop.

## Is it worth using?

**On this laptop, only if the NPU is what you have free.** It beats the other graph we could run on the NPU, but the same processor's CPU cores and
built-in GPU were faster at all seven sizes. Milliseconds, the median of three fresh starts with 15 rounds each:

| Tokens, heads | Ours on the NPU | llama.cpp's graph on the NPU | Best on the CPU | Best on the built-in GPU |
|---|---:|---:|---:|---:|
| 128, 4 | 1.60 | 1.83 | **0.75** | 0.80 |
| 256, 8 | 3.65 | 4.68 | 2.59 | **2.54** |
| 384, 1 | 2.77 | 4.96 | **0.68** | 1.76 |
| 512, 32 | 30.3 | 36.5 | **23.2** | 24.7 |
| 1,024, 4 | 8.59 | 9.76 | **6.07** | 6.10 |
| 1,024, 16 | 26.0 | 35.5 | 24.0 | **22.4** |
| 2,048, 12 | 41.6 | 56.9 | 37.3 | **34.5** |

- **On average ours is 1.31x as fast as llama.cpp's graph** (1.31 to 1.32x per start), 0.62x as fast as the CPU and 0.71x as fast as the built-in GPU.
- **llama.cpp's graph** is the one it builds for newer Intel NPUs, [written again by us in Python](../../bench/npu/rivals/llamacpp.py), with 16, 64 or 128 tokens per chunk. The fastest counts. At 384 tokens and 1 head, only the version
  with 16 compiled. Without that size, ours is 1.25x as fast.
- **On the CPU and the GPU** the fastest of three counts: OpenVINO's own Gated DeltaNet operation, our graph and llama.cpp's. That operation didn't run on our NPU.
- Three of the five planned starts are done. [Raw numbers](../../../docs/claims/npu.json), [the plan](../../../docs/CLAIMS.md).

## Try it

It needs Windows 11 with an Intel NPU, WSL, and `pip install openvino==2026.5.1 numpy` in a Python on Windows. In WSL, in `gated-deltanet/`:

```bash
export CHIP=npu OPENVINO_PYTHON=/mnt/c/path/to/venv/Scripts/python.exe
python -m gdn.graph kernels/npu-graph/v1_blocks.py                                      # compile it
python -m gdn.graph kernels/npu-graph/v1_blocks.py --report                             # what one run spends its time on
python -m pytest tests/test_gated_deltanet.py --impl kernels/npu-graph/v1_blocks.py     # the exact tests, on the NPU
python -m bench.bench_npu --impl kernels/npu-graph/v0_plain.py kernels/npu-graph/v1_blocks.py
```

**Check every graph's answers.** With this NPU and driver, both of OpenVINO's compilers turned some right graphs into wrong ones. The exact
tests catch that. Then this says if the graph or the compiler is to blame:

```bash
python -m gdn.graph my_graph.py --why
```

It runs the same graph on the processor. If that's right, it looks for a step that differs on the NPU though what it's made from is right, and names the line that made it.
The faults we know of, and what to write instead, are under `faults` in [chips.toml](../../../chips.toml). We saw them with OpenVINO 2026.5.1 and its own
compiler (`PLUGIN`). Other versions may differ.
