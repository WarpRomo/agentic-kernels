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
- Random inputs, one layer, one laptop. Not raced against Intel's own Gated DeltaNet operation.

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

It runs the same graph on the processor. If that's right, it looks for the first step that differs on the NPU, and names the line that made it.
The faults we know of, and what to write instead, are under `faults` in [chips.toml](../../../chips.toml). We saw them with OpenVINO 2026.5.1 and its own
compiler (`PLUGIN`). Other versions may differ.
