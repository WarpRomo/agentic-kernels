# Agentic kernels

An agentic system for writing and tuning kernels, the small programs that do the heavy math on a chip, and for taking them from one chip
to another. The coding agent you already have writes the kernels. Exact tests decide whether a kernel is right, and timing on the real
chip decides whether it is kept.

It's one of three connected projects in which agents optimize AI computing, from kernels to compilers. This one works on single kernels.
[agentic-attention](https://github.com/WarpRomo/agentic-attention) improves an ML compiler, which turns whole models into kernels of its
own. [agentic-compute-proofs](https://github.com/WarpRomo/agentic-compute-proofs) checks and proves optimizations in Lean.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
flowchart TB
    S["Starting kernel"] --> A[AI agent]
    A -- "new version" --> T["Tests against an exact reference,<br/>then timing on the chip"]
    T -- "wrong or slower" --> A
    T -- "fastest so far" --> K["Best kernel + lessons"]
    K -- "next round" --> A
    K -- "new chip" --> N["AI agent on another chip,<br/>same loop"]
    classDef ours fill:#1f6feb,stroke:#1f6feb,color:#ffffff
    class A,N ours
```

**The same loop works on GPUs, CPUs and NPUs.** A new chip needs a description for the agent, a way to run a kernel, exact tests and a timer:

| Chip | What works today |
|---|---|
| **GPU** (NVIDIA and Intel) | Tuned by agents, with results below |
| **NPU** (Intel) | Tuned by agents, with results below |
| **CPU** | Agents tune kernels through the same loop |

## Results

Our best kernels on one laptop, with an RTX 5060 and a Core Ultra 7 255HX that has its own GPU and NPU:

| Kernel | Chip | Speed | Written by |
|---|---|---|---|
| [Flash Attention](flash-attention/), the core step of most transformers | NVIDIA GPU | About level with PyTorch's best, up to 4% slower in 5 of 40 comparisons | Claude Code directly |
| | Intel GPU | **1.3 to 2.0x faster** than PyTorch | The agent loop |
| [Gated DeltaNet](gated-deltanet/), attention with a memory of fixed size, used in Qwen3.5 | NVIDIA GPU | **11% faster** than FlashQLA on average, 1.5 to 2.5x faster than flash-linear-attention's own kernels | The agent loop |
| | [Intel NPU](gated-deltanet/kernels/npu-graph/) | **4.5 to 10x faster** than the agents' best C kernel for this NPU. Built with Intel's OpenVINO, which can use the NPU's matrix hardware | Claude Code directly |
| [Sampler](sampler/), picks which tokens a model may choose next | NVIDIA GPU | **1.2 to 1.7x faster** than vLLM when many tokens are kept, usually up to 18% slower when few are, and 4 to 9x slower when one token is forced | Claude Code directly |

Each project's page has the full tables and how they were measured.

**A faulty C kernel can make Windows reset the NPU:** [read this first](gated-deltanet/kernels/npu/#is-it-safe).

This is one run of the loop, for Flash Attention on the Intel GPU. Three agents made 24 tries in two rounds, and the best one was 1.7x as fast as the kernel they started from, in the quick timing that each try gets. Each dot is one
try. [Every try, with its idea and code](flash-attention/runs/intel/)

![Speed of every try on the Intel GPU](flash-attention/runs/intel/attempts.svg)

## How it works

1. **A new agent starts each round.** It gets the best kernel so far, notes on earlier tries, a description of the chip and the lessons that fit.
2. **It changes the kernel and hands it in.** By default it has four tries per round.
3. **The loop tests it** against a slow, exact 64-bit version, with odd sizes and hard inputs. The agent can't change these tests. A wrong kernel is never timed.
4. **The loop times it** in turns with the starting kernel, on a quiet computer. The fastest one goes to the next round.
5. **The agent writes down what it learned,** and the loop adds what it measured. These lessons go into a knowledge base for later runs and other chips.

[More about the loop and the knowledge base](loop/)

### What an agent found

In [another run](flash-attention/runs/intel-long/), an agent started from a plain Flash Attention kernel for the Intel GPU. Two ideas made the biggest difference:

- **Do several rows at once.** The plain kernel reads all keys and values again for every query. The agent's kernel keeps several queries in registers, the chip's fastest memory, and goes
  through the keys and values once for all of them. Each value it loads is used several times.
- **Stop the compiler from filling the registers.** The compiler copied parts of the queries into registers ahead of time, until there was no room left and data spilled into slow memory. The agent added an
  empty assembly statement that claims to change the queries, so the compiler can't copy them early. The time fell from 46.8 to 16.6 ms.

The agent wrote both down as a lesson, and added how to notice the same problem on another chip.

### Design choices

- **Every race includes an exact copy of the best kernel.** A new one has to win by more than the copy differs from the original.
- **Close calls are timed in three fresh starts,** because the same code can differ by a few percent from one start to the next.
- **Some tests stay hidden from the agents.** A kernel can pass every test it was tuned on and still be wrong elsewhere.
- **Notes instead of one long conversation.** A run can stop at any point and carry on, and you can read everything an agent knew.
- **Agents write the lessons, the loop writes the numbers.** An agent's opinion of its own work isn't evidence.

[Why, and what each choice costs](docs/design.md)

## Try it

You need Linux or WSL2, Python 3.11 or newer, git and `g++`. This sets up the CPU:

```
git clone https://github.com/WarpRomo/agentic-kernels && cd agentic-kernels
python3 -m venv .venv && . .venv/bin/activate
pip install numpy pytest
pip install torch --index-url https://download.pytorch.org/whl/cpu
python loop/loop.py setup       # what works on this computer, and what is missing
```

Then open the folder in Claude Code and ask for what you want:

| You want to | Ask your agent |
|---|---|
| **Tune a kernel** | "Tune log-linear-attention on my CPU" |
| **Take a kernel to another chip** | "Take the Intel GPU's flash-attention kernel to my CPU" |
| **See every try** | "Show me the report" |
| **Keep the lessons** | "Add the lessons to the knowledge base" |
| **Read the lessons** | "What have the agents learned?" |
| **Add a chip or a kernel** | "Add my chip to flash-attention" |

A round can use 100,000 tokens of your plan. The agents' code runs on your computer as you, [without a sandbox](loop/#safety).

The chip descriptions are of our laptop, so check yours before you start. [Setup for GPUs and the NPU, and the same steps as commands](docs/setup.md)

## Limitations

- Measured on one laptop, with random inputs and one layer at a time. No whole model was timed.
- Kernels are tested, not proven correct.
- Tested with Claude Code as the agent.
- How much a kernel or its lessons help on another chip isn't measured.

## Links

[Setup and commands](docs/setup.md) · [Design choices](docs/design.md) · [What each run taught us](loop/LEARNED.md) ·
[Related work and credit](docs/design.md#built-on) · [License: Apache-2.0](LICENSE)
