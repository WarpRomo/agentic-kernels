# Gated DeltaNet on Intel's NPU

C kernels for the four small programmable cores (ACT-SHAVE) of the NPU in Intel's Core Ultra chips, run with
[npunlock](https://github.com/hsfzxjy/npunlock). Tested on one computer only: Core Ultra 7 255HX, NPU 3720, Windows 11, driver
32.0.100.5540.

**OpenVINO is still much faster.** It uses the NPU's matrix hardware, which a C kernel can't. Milliseconds, median of 9 rounds,
copies included:

| Tokens, heads | [v0](v0_plain.c), plain C | [v1](v1_one_pass.c) | [v2](v2_agents.c) | OpenVINO, blocks of 128 tokens |
|---|---:|---:|---:|---:|
| 128, 4 | 99.3 | 17.4 | 5.8 | **1.3** |
| 1,024, 4 | 794 | 140 | 44.6 | **8.8** |
| 1,024, 16 | 3,176 | 566 | 179 | **25.5** |
| 4,096, 4 | 3,175 | 567 | 179 | **34.8** |
| 2,048, 12 (new to the agents) | 4,765 | 844 | 274 | **41.4** |

v0 and v1 were written by Claude Code, directly in one session. **v2 was written by the [agent loop](../../../loop/):** two agents, one
after the other, starting from v0 without seeing v1. It is about 17.7x faster than v0 and 3x faster than v1. [Every try](../../runs/npu/). It passes the same exact tests as the GPU kernels. It
writes outputs below 0.00006 as zero.
[All numbers](../../results/npu.json), [and at sizes the agents didn't know](../../results/npu-new-sizes.json).

## Is it safe?

**A faulty kernel can make Windows reset the NPU.** That happened once, before the checks below existed. The NPU recovered by itself. Since then:
- Every launch is first done on the processor, with memory checks, a limit on steps and a limit on stack. If anything is
  off, the NPU never sees it.
- The NPU's own rounded memory goes into the next launch, so the processor rehearses each launch with exactly that memory. Timed runs repeat
  the same launches, and stop if the memory comes out different.
- Code that could mean something else on the two chips is refused, such as the size of a pointer, conditions in the preprocessor and assembly.
- **A gap remains.** Inside one launch the two chips round differently, and memory that a kernel never set can hold anything. So a loop
  whose length depends on a calculated value can still end on one chip only. Read a kernel before you run it, and keep loop lengths
  independent of the data.
- The NPU is checked before the first launch and after the last one.
- If a launch fails, `npu-stopped.txt` is written to the build folder and nothing uses the NPU until you have looked into it and
  deleted it. The loop stops too, without blaming the kernel.

This lowers the risk but doesn't remove it. It's your computer, so your decision.

## Set it up

**Not tested from scratch:** npunlock, OpenVINO and MoviTools were already installed when we tried this guide from a fresh clone.

You need Windows with an Intel NPU 3720 and its driver, and WSL2 for the tests and the loop.

1. In Windows, make a Python environment with npunlock (we used commit `621fc2c2`) and numpy.
2. npunlock needs Intel's MoviTools to compile. We can't include them: follow npunlock's guide, "Getting MoviTools". You only need the
   extracted files. Don't run an installer from that package.
3. For the race, make a second Windows environment with `openvino==2026.5.1` and numpy.
4. In WSL, install gcc, and `pip install numpy pytest torch`. Then, with your own paths:

```
export CHIP=npu
export NPU_PYTHON=/mnt/c/path/to/npunlock-env/Scripts/python.exe
export OPENVINO_PYTHON=/mnt/c/path/to/openvino-env/Scripts/python.exe
export NPUNLOCK_MOVITOOLS_DIR='C:\path\to\MVC_DEPEND'
cd gated-deltanet
python -m pytest tests/test_npu_guard.py                                            # the checks, without the NPU
python -m pytest tests/test_gated_deltanet.py --impl kernels/npu/v2_agents.c        # the exact tests, on the NPU
python -m bench.bench_npu --impl kernels/npu/v2_agents.c openvino:blocks:128:PLUGIN
```

To let agents improve it, from the main folder: `python loop/loop.py run gated-deltanet npu --name mine`

npunlock is by its authors, under Apache 2.0. It does the hard part: running your own code on this NPU at all.
