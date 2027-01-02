# Our main claims, and how sure we are

All of it is from one laptop with an RTX 5060 and a Core Ultra 7 255HX, with random inputs. "Fresh starts" are new starts of the program that times, not new tries by an agent. **Each agent round in this repo ran once,** unless it says otherwise.

## Speed

| Claim | Evidence | How sure | What would prove it wrong |
|---|---|---|---|
| Flash Attention on the NVIDIA GPU is about the same as PyTorch | 1.00x in five starts (1.00 to 1.01x), 20 sizes. Slower at 12. [Data](claims/nvidia.json) | Sure for this GPU | A start outside 0.97 to 1.03x |
| The sampler is 1.44x vLLM's Triton kernel with many tokens kept, 0.93x with few | Five starts, all within 0.01x. 4 and 12 cases. [Data](claims/sampler.json) | Sure for these inputs. "Many" is one pattern at four batch sizes. FlashInfer, which vLLM prefers on NVIDIA, wasn't raced | Real model outputs, or FlashInfer |
| Gated DeltaNet on the Intel NPU is 1.31x llama.cpp's graph for newer NPUs, and slower than the same laptop's CPU (0.62x) and built-in GPU (0.71x) | Three of five planned starts, 7 sizes. [Data](claims/npu.json) | Fairly. We rewrote llama.cpp's graph in Python, and never compared it with the original | The original graph, or Intel's own operation on an NPU where it runs |
| Gated DeltaNet on the NVIDIA GPU is 1.23x FlashQLA | Three starts. [Data](../gated-deltanet/results/rtx5060-laptop-v6.json) | Fairly. FlashQLA ran as its authors set it up for other GPUs | FlashQLA tuned for this GPU |
| Flash Attention on the Intel GPU is 1.7x PyTorch by the GPU's clock, 1.53x called from PyTorch | Three starts at 16 sizes for both, 1.70x in each by the GPU's clock, [data](../flash-attention/results/intel-laptop-gpu-from-pytorch.json). They used v4 as it is now, with its [repair for an infinity in the last row](../flash-attention/LOG.md). One earlier start before the repair also gave 1.7x, [data](../flash-attention/results/intel-laptop-gpu-v4.json). The two versions are equally fast (1.003x, between 0.989x and 1.022x, [data](../flash-attention/results/intel-laptop-gpu-v4-fix.json)) | Fairly. PyTorch isn't on a slow path here: oneDNN's own log shows its fused attention with tuned micro-kernels (`sdpa,ocl:micro:reusable`). In a first look at three sizes, OpenVINO's attention was 1.8 to 2x slower than ours. Its full race is planned | Five starts that reach 1x, or a faster OpenVINO |
| Flash Attention on the CPU is 1.7x PyTorch | Three starts, and whole starts differ by up to 35%. [Data](../flash-attention/results/core-ultra-7-cpu.json) | The direction yes, the size less so. OpenVINO wasn't raced | Five starts that reach 1x, or a faster OpenVINO |

## Right answers

| Claim | Evidence | How sure | What would prove it wrong |
|---|---|---|---|
| Each kernel gives the right answer, within the error of its tests | Exact answers in 64 bits at many shapes, hidden tests for Flash Attention and Gated DeltaNet on the GPU | For the shapes and values tested. No proof. The sampler and the NPU have no hidden tests. Infinity in one of the last rows did get through once, see [the log](../flash-attention/LOG.md) | Any input inside the promised range with a wrong answer |
| Our NVIDIA Flash Attention is about as exact as PyTorch's | Typical error 2 to 7% higher, largest single error up to 43% higher. [Data](../flash-attention/results/rtx5060-laptop.json) | Sure for random inputs | |

## The loop

| Claim | Evidence | How sure | What would prove it wrong |
|---|---|---|---|
| Agents in the loop wrote the fastest kernels here for Flash Attention on the Intel GPU and the CPU, and for Gated DeltaNet on the NVIDIA GPU | Every try is saved in the projects' `runs/` | That it happened: sure. How often it would happen again: unknown, each round ran once | |
| The loop's tests and timings make agents better | **Not shown.** No agent got the same task without them | Unknown | It needs a control: the same task with one try and no feedback |
| Lessons from one chip help on the next | **Not shown.** In [the first comparison](../loop/LEARNED.md), an agent without any came almost as far | Unknown | |

## Predictions that turned out wrong

- **The NPU:** we expected our graph to be about level with the same processor's CPU and GPU. It was slower than both at all seven sizes.

## The plan for timing the main speeds again (January 1, 2027, written before the runs)

Most speeds in the README come from one to three starts of the program. That's too few to say how much they vary. So each is timed again:

- **Question:** is each kernel really faster than the public one, and by how much?
- **Measure:** how many times as fast ours is, averaged over all sizes with the geometric mean, once per start. Where there are several public kernels, the fastest one counts at each size.
- **Repeats:** five fresh starts, each with all sizes. We report the median of the five averages, and the lowest and highest. All five count. A start is only repeated if the program fails or another program used the computer, and then we say so.
- **"Faster"** needs every start's average above 1x. Otherwise it's "about the same".
- **Stop** after five starts, whatever comes out.
- **We expect** about what the README says: Flash Attention 1.7x on the Intel GPU and the CPU and 1.0x on the NVIDIA GPU, Gated DeltaNet 1.23x FlashQLA, the sampler about 1.45x with many tokens kept and 0.93x with few.
- **Same sizes, inputs and kernels as on each project's page.** `tools/headlines.py` has the exact commands.

### Does the loop beat a plain coding agent? (added January 1, 2027, before any run)

We haven't shown that our loop adds anything to one agent that works alone. This test can show that it doesn't.

- **Task:** Log-Linear Attention on the CPU, from the plain starting kernel. Both sides get the same start, chip description, visible tests, timer and limits: 600,000 new tokens and 60 minutes of computing. Same model and settings, `claude-opus-5-6`. No web, and no finished kernels to look at.
- **The plain agent** works in one go, with as many tests and timings as it likes, and with good advice: test first, time again, and time an exact copy to see the noise. **The loop** uses its own prompt, its judge, lessons and up to 3 new agents.
- **Five runs each,** in an order drawn beforehand. Before them, one plain agent alone: if it already gets over 90% of the best gain we know (on a log scale), the task has no room, and we take another one. That run doesn't count.
- **Judge:** a new set of hidden tests that neither side had, written by somebody who knew only the specification. Then all final kernels race in five fresh starts, half of the time at sizes nobody was told.
- **What counts:** the final speed over the starting kernel, and 1.0x for a wrong kernel. Exact permutation test, two-sided. Also the number of wrong kernels, and how much each side overrates its own speed.
- **Only large differences can show with five runs each.** If runs of the same kind typically differ by 1.3x, which is a guess, a true gap of 1.5x is found about half of the time.
- **What we'll write:** if the loop is faster, that it helps on this task. If the plain agent is, that the loop costs speed here, at the top of the README. If there's no clear difference, that we can't show that the loop beats a plain agent, and the README stops leading with it.
- **We expect** about the same speed, within 1.3x, and fewer wrong or overrated kernels from the loop.

### OpenVINO on the Intel GPU (added January 1, 2027, before its full race)

A reviewer asked if PyTorch is a weak rival on this GPU. So OpenVINO's attention joins: five starts, 12 rounds, the 12 sizes up to 2,048 tokens, and the faster of the two counts at each size. Its time comes from its own profile of the GPU. Before this plan we saw three sizes with 3 rounds. OpenVINO
was slightly faster than PyTorch at head size 64 and slower at 128, and ours was faster than both. We expect the average to stay near 1.7x.

**At odd lengths, too:** 499, 1,001 and 1,999 tokens, which no tile divides, with the same rivals and repeats. We expect a little less than at 512 to 2,048, because the last tile is partly empty.

### A sweep that beat our agents (added January 1, 2027, before v5's race)

- **What we found:** on the Intel GPU, v4 works on 10 rows per thread for 64 channels. The agents never saw a time for 64 channels, because all sizes that our loop gave them had 128. So they guessed. A sweep over 4 to 14 rows found 12 to be 9 to 12% faster at four sizes. So v5 is v4 with 12 rows. That's from one start. Another program was using the computer during the other two, so we don't count them and will repeat them.
- **What's still to measure:** v5 against v4, v3 and PyTorch at all 16 sizes, five starts, 12 rounds.
- **We expect** v5 to be about 1.10x v4 and 1.07x v3 at 64 channels, and the same as v4 at 128, where nothing changed.

### Is the NPU slow, or our graph? (added January 1, 2027, before these runs)

- **Question:** is there room for a faster graph on this NPU?
- **Measure:** at the seven sizes, the time of a graph that does almost nothing (starting and copying), of one with only the seven matrix products per block that we can't avoid, and of our graph on half of the tokens. Next to them our whole graph on the NPU and the fastest graph on the CPU. Five starts, 15 rounds.
- **How we read it:** if the bare products alone take longer than the CPU's whole run, this NPU can't win at that size with OpenVINO and blocks of this kind. If they take under 0.77 of our graph's time and less than the CPU, there is room for 1.3x or more. In between we're close to what the tools give.
- **No proof:** another method may need fewer products.
- **We expect** room at the small sizes, where starting and copying count most, and little at the large ones.

### The Intel NPU, Gated DeltaNet (added January 1, 2027, before these runs)

Before this, we compared our OpenVINO graph only with our own C kernel.

- **Question:** is our graph faster than what somebody gets without us, on this NPU and on the other chips inside the same processor? And does the NPU need less energy?
- **Compared with, on the NPU:** the graph that llama.cpp's OpenVINO backend builds for newer NPUs, which we [wrote again in Python](../gated-deltanet/bench/npu/rivals/llamacpp.py). With 16 tokens per chunk, its default, and with 64 and 128. The fastest counts at each size.
- **Compared with, on the CPU and the built-in GPU:** OpenVINO's own Gated DeltaNet operation, our graph and llama.cpp's. The fastest counts.
- **Left out:** OpenVINO's own operation on the NPU. It didn't run on our NPU.
- **Sizes:** the seven from the NPU's page. 15 rounds, five starts, time from arrays in memory to arrays in memory.
- **Energy:** at 1,024 tokens with 4 and with 16 heads, each runs for 8 seconds per start. We read Windows' meter for the whole processor package, and subtract what it uses while nothing runs. Five starts.
- **What we saw before this plan:** two sizes in one start, with other programs running. Ours was 1.1 and 1.4x as fast as llama.cpp's best, and about level with the CPU and the GPU. We expect the same, and less energy on the NPU.

**Called from PyTorch (added January 1, 2027, after one start with two sizes, before the runs that count):** the same seven sizes, 9 rounds, five starts, with `bfloat16` tensors shaped like a model's. Compared with a plain loop over the tokens in PyTorch on the CPU, and with our
graph without PyTorch around it. In the first look it was about 4x as fast as the loop, and 5 to 17% slower than the graph alone.
