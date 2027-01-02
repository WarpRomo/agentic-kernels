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
