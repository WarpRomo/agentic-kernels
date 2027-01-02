# Our main claims, and how sure we are

## The plan for timing the main speeds again (January 1, 2027, written before the runs)

Most speeds in the README come from one to three starts of the program. That's too few to say how much they vary. So each is timed again:

- **Question:** is each kernel really faster than the public one, and by how much?
- **Measure:** how many times as fast ours is, averaged over all sizes with the geometric mean, once per start. Where there are several public kernels, the fastest one counts at each size.
- **Repeats:** five fresh starts, each with all sizes. We report the median of the five averages, and the lowest and highest. All five count. A start is only repeated if the program fails or another program used the computer, and then we say so.
- **"Faster"** needs every start's average above 1x. Otherwise it's "about the same".
- **Stop** after five starts, whatever comes out.
- **We expect** about what the README says: Flash Attention 1.7x on the Intel GPU and the CPU and 1.0x on the NVIDIA GPU, Gated DeltaNet 1.23x FlashQLA, the sampler 1.45x with many tokens kept and 0.93x with few.
- **Same sizes, inputs and kernels as on each project's page.** `tools/headlines.py` has the exact commands.

### The Intel NPU, Gated DeltaNet (added January 1, 2027, before these runs)

We compared our OpenVINO graph only with our own C kernel. That says little, because nobody would use that kernel. So:

- **Question:** is our graph faster than what somebody gets without us, on this NPU and on the other chips inside the same processor? And does the NPU need less energy?
- **Compared with, on the NPU:** the graph that llama.cpp's OpenVINO backend builds for newer NPUs, which we [wrote again in Python](../gated-deltanet/bench/npu/rivals/llamacpp.py). With 16 tokens per chunk, its default, and with 64 and 128. The fastest counts at each size.
- **Compared with, on the CPU and the built-in GPU:** OpenVINO's own Gated DeltaNet operation, our graph and llama.cpp's. The fastest counts.
- **Left out:** OpenVINO's own operation on the NPU. We have no time for it there.
- **Sizes:** the seven from the NPU's page. 15 rounds, five starts, time from arrays in memory to arrays in memory.
- **Energy:** at 1,024 tokens with 4 and with 16 heads, each runs for 8 seconds per start. We read Windows' meter for the whole processor package, and subtract what it uses while nothing runs. Five starts.
- **What we saw before this plan:** two sizes in one start, with other programs running. Ours was 1.1 and 1.4x as fast as llama.cpp's best, and about level with the CPU and the GPU. We expect the same, and less energy on the NPU.

**Called from PyTorch (added January 1, 2027, after one start with two sizes, before the runs that count):** the same seven sizes, 9 rounds, five starts, with `bfloat16` tensors shaped like a model's. Compared with a plain loop over the tokens in PyTorch on the CPU, and with our
graph without PyTorch around it. In the first look it was about 4x as fast as the loop, and 5 to 17% slower than the graph alone.
