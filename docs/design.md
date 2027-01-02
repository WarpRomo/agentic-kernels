# Design choices and background

| Choice | Why | What it costs |
|---|---|---|
| **An exact copy of the best kernel is in every race,** and a new kernel has to win by more than the copy is off | Timing on a laptop is easy to get wrong. On our CPU, a copy once came out anywhere from 0.86x to 1.19x as fast as the original, because the slow plain kernel let the other cores fall asleep. After [the fix](../loop/#what-the-loop-checks) it's usually within 2%, with 5.4% as the worst of 25 starts. On the GPUs it was within 0.2% in the few starts tried | One more kernel to time in each race |
| **Close calls are timed in three fresh starts,** and the median counts | The same code can differ by a few percent from one start to the next. In our trial, a gain of 7% in one start turned out to be 1% | Up to three times the timing for those tries |
| **Tests first, timing after,** plus hidden checks that agents never see | A fast kernel that is wrong is worthless, and one can pass every test it was tuned on and still be wrong elsewhere | Someone has to write an exact reference and hard inputs for each kernel |
| **A new agent every round,** with notes instead of a long conversation | A run can stop and carry on at any point, and what an agent knows is in files that anyone can read | Each agent has to understand the kernel again |
| **Agents write the lessons, the loop writes the numbers** | An agent's opinion of its own work isn't evidence | A try can change several things at once, so a gain still doesn't prove one lesson right |
| **Speedups are averaged over sizes with the geometric mean** | The slowest size can take 30 times longer than the fastest, so adding up times would only show the slowest | The average isn't the speedup of any real workload, so every project also lists each size |

## Who wrote what

| | Kernels |
|---|---|
| **By the agent loop** | Gated DeltaNet v5 and v6 for the NVIDIA GPU (one part of v6 was changed by hand) and Flash Attention v3 and v4 for the Intel GPU, the fastest here for their job, and the C kernel v2 of Gated DeltaNet for the Intel NPU |
| **By Claude Code directly, in one session** | All the others, including the ones the agents started from, plus the references, tests, benchmarks and the loop |

**What the agents added** to the GPU kernels they started from: up to 17% for Gated DeltaNet v5 on the NVIDIA GPU and up to 35% more for v6, and up to 2x for Flash
Attention on the Intel GPU.

This is the run on the Intel GPU: three agents, two rounds, 24 tries. Each dot is one try, compared with the kernel they
started from. [Every try, with its idea and code](../flash-attention/runs/intel/). [A later run](../flash-attention/runs/intel-long/) began at the plain kernel
and got as far in 11 tries.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../flash-attention/runs/intel/attempts-dark.svg">
  <img alt="Speed of every try on the Intel GPU" src="../flash-attention/runs/intel/attempts-light.svg" width="600">
</picture>

## What has been tried

The GPU results come from an earlier version of the loop. The current one adds the knowledge
base and moving between chips. It passes its tests. Agents have used it on the NPU ([C kernels](../gated-deltanet/runs/npu/) and [graphs](../gated-deltanet/runs/npu-graph/)), in one long run on the Intel GPU, and in a small trial on an
NVIDIA GPU and a CPU, which was there to find problems in the loop. [What each run taught us about the loop](../loop/LEARNED.md). Whether that helps an agent isn't shown: in [the one check](../loop/LEARNED.md) so far, an agent without it came within 4% of our best kernel. The knowledge base starts empty and fills up with your own runs, so at first only the kernel moves to a new chip. Tested with Claude Code as the agent.

## What's next

- **What helps an agent most on a new chip?** Lessons from another chip, its finished kernel, both, or neither. The
  [experiment](../loop/#the-experiment) is built. For Flash Attention on a CPU we [stopped before it](../loop/LEARNED.md), because an agent with neither came within 4% of our best. It
  needs a kernel or a chip where an agent alone falls short.
- **One Gated DeltaNet kernel for every batch.** v6 is the fastest up to 48 heads at once, and v5 above that.

## Built on

- **How we time:** [Hoefler and Belli](https://htor.inf.ethz.ch/publications/img/hoefler-scientific-benchmarking.pdf) (SC 2015) on measuring and
  reporting performance, [Kalibera and Jones](https://kar.kent.ac.uk/33611/) (ISMM 2013) on repeating at the level that varies, for us
  a fresh start, and Mytkowicz et al., "Producing Wrong Data Without Doing Anything Obviously Wrong!" (ASPLOS 2009), on harmless-looking
  details that decide a result. Our geometric means go against Hoefler and Belli's advice to average times instead of ratios, for the reason above.
- **Agents that write kernels and keep what they learn** are an active field. [ARTISAN](https://arxiv.org/abs/2612.36066) keeps a guide only if
  fresh agents do well with it. [KOPE](https://arxiv.org/abs/2608.25570) and [Kanon](https://arxiv.org/abs/2612.41831) measured lessons
  that moved between chips. All three are preprints.
- **The kernels:** each project's README lists the papers and code it learned from.

## Credit

- `sampler/baselines/vllm_triton/` is an unmodified copy of [vLLM](https://github.com/vllm-project/vllm)'s kernel, under Apache-2.0.
  [Where it came from](../sampler/baselines/vllm_triton/PROVENANCE.md).
- The NPU kernels run through [npunlock](https://github.com/hsfzxjy/npunlock), under Apache-2.0. It isn't included.
- `gated-deltanet/bench/npu/rivals/llamacpp.py` is translated from [llama.cpp](https://github.com/ggml-org/llama.cpp)'s OpenVINO backend, under MIT.
- Everything else was written here, with Claude Code. Each project's README lists the papers and code it learned from.
