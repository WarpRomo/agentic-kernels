# Agentic kernels

An agentic system that writes and tunes kernels and takes them from one chip to another. It runs on GPUs, CPUs and an NPU today,
and is built to extend to other accelerators. The coding agent you already have writes the kernels. Tests against an exact
reference decide whether a kernel is right, and timing on the real chip decides whether it is kept. What each agent learned goes
into a knowledge base for the next one.

Part of three connected projects: this one, [agentic-attention](https://github.com/WarpRomo/agentic-attention), an agentic system for
improving ML compilers, and [agentic-compute-proofs](https://github.com/WarpRomo/agentic-compute-proofs), which checks and proves
optimizations in Lean.

**Three kinds of chip work today: GPU, CPU and NPU.**

| Kind | Chip | Status |
|---|---|---|
| **GPU** | NVIDIA GPU (RTX 5060) | Tuned by agents, [with results](#results) |
| **GPU** | Intel GPU (built into a Core Ultra 7 255HX) | Tuned by agents, [with results](#results) |
| **CPU** | Tried on the Core Ultra 7 255HX | Works through the loop. Agents have tuned a kernel in test runs, but no CPU results are published yet |
| **NPU** | Intel NPU (NPU 3720, in the same Core Ultra 7 255HX) | Optional. Tuned by agents, [with results](#results), on one laptop only. **A faulty kernel can make Windows reset the NPU:** [read this first](gated-deltanet/kernels/npu/#is-it-safe) |

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
flowchart TB
    S["Starting kernel"] --> A[AI agent]
    A -- "new version" --> T["Tests against an exact reference,<br/>then timing on the chip"]
    T -- "wrong or slower" --> A
    T -- "fastest so far" --> K["Best kernel + knowledge base<br/>lessons, and what was measured on each chip"]
    K -- "next round" --> A
    K -- "new chip" --> N["AI agent on another chip,<br/>same loop"]
    classDef ours fill:#1f6feb,stroke:#1f6feb,color:#ffffff
    class A,N ours
```

## How it works

A kernel is the small program that does the heavy math on a chip. In each round:

1. **A new agent starts** with the best kernel so far, the results of earlier tries, a description of the chip and the
   lessons that fit. It works in its own folder.
2. **It changes the kernel and hands it in.** By default it has four tries per round.
3. **The loop tests it** against a slow, exact 64-bit version, with odd sizes and hard inputs. The tests come from the
   project, so the agent can't change them. A wrong kernel is never timed, and the agent gets the reason.
4. **The loop times it** in turns with the starting kernel, on a quiet computer. The fastest one goes to the next round.
5. **The agent writes down what it learned:** what to do or avoid, why it works, and when it should hold on another chip.
   The loop adds what was measured. Every try is saved, including the failures.

It stops after the number of rounds you set, or after two rounds without a gain. If it's interrupted, the same command
carries on. [More on the loop and the knowledge base](loop/)

**The loop doesn't depend on the kind of chip.** A chip needs a description for the agent, a way to compile and run a kernel, the
project's exact tests, and a timer.

## Run it with your own coding agent

You need Linux or WSL2, Python 3.11 or newer, and git. This is the setup for a CPU, which also needs `g++`:

```
git clone https://github.com/WarpRomo/agentic-kernels && cd agentic-kernels
python3 -m venv .venv && . .venv/bin/activate
pip install numpy pytest
pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pytest loop/tests     # tries the loop itself, with a stand-in for the agent
python loop/loop.py setup       # what works on this computer, and what is missing
```

For a GPU, follow the setup in the README of [flash-attention](flash-attention/#try-it) (Intel GPU) or
[gated-deltanet](gated-deltanet/#try-it) (NVIDIA GPU). An Intel NPU needs [more setup](gated-deltanet/kernels/npu/#set-it-up), and we
haven't tested installing npunlock, OpenVINO and Intel's MoviTools from scratch. These are ready to run:

| Project | Chips |
|---|---|
| `log-linear-attention` | `cpu`, `rtx5060` |
| `flash-attention` | `cpu`, `intel` (the GPU) |
| `gated-deltanet` | `rtx5060`, `npu` |

The descriptions in [chips.toml](chips.toml) are of our laptop. If your chip is a different one, `setup` says so. Change the description
first, because the agents rely on it. On another NVIDIA GPU, also change `sm_120` in the project's `task.toml`.

Then open the repo in Claude Code and ask for what you want. It follows [these instructions](.claude/skills/tune-kernel/SKILL.md)
and starts a new subagent for each round.

| You want to | Ask your agent | Or run |
|---|---|---|
| **Tune a kernel** | "Tune log-linear-attention on my CPU" | `python loop/loop.py run log-linear-attention cpu --name first` |
| **Take a kernel to another chip** | "Take the Intel GPU's flash-attention kernel to my CPU" | `python loop/loop.py port flash-attention --from intel --to cpu --name moved` |
| **See every try** | "Show me the report" | `python loop/report.py work/first` |
| **Keep the lessons** | "Add the lessons to the knowledge base" | `python loop/knowledge.py merge work/first` |
| **Read the lessons** | "What have the agents learned?" | `python loop/knowledge.py page` |
| **Add a chip or a kernel** | "Add my chip to flash-attention" | [Start from the template](template/) |

`run` prints what to do next, and you run it again after each round. `port` hands the agents the finished kernel from
the other chip and the lessons in your knowledge base that fit. A round can use 100,000 tokens of your plan. The agents' code
runs on your computer as you, [without a sandbox](loop/#safety).

**What to expect today:** the GPU results below come from an earlier version of the loop. The current one adds the knowledge
base and moving between chips. It passes its tests. Agents have used it on the NPU (two agents, eight tries, [published](gated-deltanet/runs/npu/)) and in a small trial on an
NVIDIA GPU and a CPU, which was there to find problems in the loop. What carries over between chips hasn't been measured yet. The knowledge base starts empty and fills up with your own runs, so at first only the kernel moves to a new chip. Only Claude Code has been used so far.

## Results

**GPUs.** Our best kernels against public ones, on one laptop:

| Project | What it does | NVIDIA GPU (RTX 5060) | Intel GPU (built into a Core Ultra 7 255HX) |
|---|---|---|---|
| [flash-attention](flash-attention/) | The core step of every transformer | About level with PyTorch's best kernels | 1.3 to 2.0x faster than PyTorch |
| [gated-deltanet](gated-deltanet/) | Attention with a memory that never grows, used in Qwen3.5 | 11% faster than FlashQLA on average, 1.5 to 2.5x faster than flash-linear-attention's own kernels | |
| [sampler](sampler/) | Picks which tokens a model may choose next | 1.2 to 1.7x faster than vLLM when many tokens are kept, usually up to 18% slower when few are | |

**NPU.** The agents' kernel for the Intel NPU in the same laptop, against three others:

| Project | Plain C | The kernel Claude Code wrote directly | OpenVINO, Intel's own software |
|---|---|---|---|
| [gated-deltanet on the NPU](gated-deltanet/kernels/npu/) | About 17.7x faster | About 3x faster | **4.5 to 8.5x slower.** OpenVINO uses the NPU's matrix hardware, which a C kernel can't |

**CPU.** There are no published CPU results yet.

**What the agents added** to the GPU kernels they started from: up to 17% for Gated DeltaNet on the NVIDIA GPU, and up to 2x for Flash
Attention on the Intel GPU.

This is the run on the Intel GPU: three agents, two rounds, 24 tries. Each dot is one try, compared with the kernel they
started from. [Every try, with its idea and code](flash-attention/runs/intel/). [A later run](flash-attention/runs/intel-long/) began at the plain kernel
and got as far in 11 tries.

![Speed of every try on the Intel GPU](flash-attention/runs/intel/attempts.svg)

**Who wrote what:**

| | Kernels |
|---|---|
| **By the agent loop** | Gated DeltaNet v5 for the NVIDIA GPU and Flash Attention v3 and v4 for the Intel GPU, the fastest here for their job, and Gated DeltaNet v2 for the Intel NPU |
| **By Claude Code directly, in one session** | All the others, including the ones the agents started from, plus the references, tests, benchmarks and the loop |

## Design choices

| Choice | Why | What it costs |
|---|---|---|
| **An exact copy of the best kernel is in every race,** and a new kernel has to win by more than the copy is off | Timing on a laptop is easy to get wrong. On our CPU, a copy once came out anywhere from 0.86x to 1.19x as fast as the original, because the slow plain kernel let the other cores fall asleep. After [the fix](loop/#what-the-loop-checks) it's usually within 2%, with 5.4% as the worst of 25 starts. On the GPUs it was within 0.2% in the few starts tried | One more kernel to time in each race |
| **Close calls are timed in three fresh starts,** and the median counts | The same code can differ by a few percent from one start to the next. In our trial, a gain of 7% in one start turned out to be 1% | Up to three times the timing for those tries |
| **Tests first, timing after,** plus hidden checks that agents never hear about | A fast kernel that is wrong is worthless, and one can pass every test it was tuned on and still be wrong elsewhere | Someone has to write an exact reference and hard inputs for each kernel |
| **A new agent every round,** with notes instead of a long conversation | A run can stop and carry on at any point, and what an agent knows is in files that anyone can read | Each agent has to understand the kernel again |
| **Agents write the lessons, the loop writes the numbers** | An agent's opinion of its own work isn't evidence | A try can change several things at once, so a gain still doesn't prove one lesson right |
| **Speedups are averaged over sizes with the geometric mean** | The slowest size can take 30 times longer than the fastest, so adding up times would only show the slowest | The average isn't the speedup of any real workload, so every project also lists each size |

## Limitations

- Measured on one laptop, with random inputs and one layer at a time. No whole model was timed.
- Kernels are tested, not proven correct.
- The sampler has tests and a benchmark, but isn't connected to the loop yet.
- Each project's README says where its kernel is slower.

## What's next

- **What helps an agent most on a new chip?** Lessons from another chip, its finished kernel, both, or neither. The
  [experiment](loop/#the-experiment) is built. So far only a small trial of it has run, too small to answer the question.
- **A real model.** Qwen3.5-0.8B uses Gated DeltaNet in 18 of its 24 layers. How much faster does the whole model get?
- **Gated DeltaNet with 16-bit math everywhere.** A first test was [up to 20% faster](gated-deltanet/RESULTS.md#where-v5s-lead-comes-from) than v5.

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
  [Where it came from](sampler/baselines/vllm_triton/PROVENANCE.md).
- The NPU kernels run through [npunlock](https://github.com/hsfzxjy/npunlock), under Apache-2.0. It isn't included.
- Everything else was written here, with Claude Code. Each project's README lists the papers and code it learned from.

[Apache-2.0](LICENSE).
