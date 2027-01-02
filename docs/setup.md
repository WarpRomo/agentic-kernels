# Setup and commands

## Chips

| Kind | Chip | Status |
|---|---|---|
| **GPU** | NVIDIA GPU (RTX 5060) | Tuned by agents, [with results](../README.md#results) |
| **GPU** | Intel GPU (built into a Core Ultra 7 255HX) | Tuned by agents, [with results](../README.md#results) |
| **CPU** | Core Ultra 7 255HX | Tuned by agents, [with results](../README.md#results) |
| **NPU** | Intel NPU (NPU 3720, in the same Core Ultra 7 255HX) | Tuned by agents, [with results](../README.md#results), on one laptop only. **A faulty kernel can make Windows reset the NPU:** [read this first](../gated-deltanet/kernels/npu/#is-it-safe) |

## Set it up

You need Linux or WSL2, Python 3.11 or newer, and git. This is the setup for a CPU, which also needs `g++`:

```
git clone https://github.com/WarpRomo/agentic-kernels && cd agentic-kernels
python3 -m venv .venv && . .venv/bin/activate
pip install numpy pytest
pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pytest loop/tests     # tries the loop itself, with a stand-in for the agent
python loop/loop.py setup       # what works on this computer, and what is missing
```

For a GPU, follow the setup in the README of [flash-attention](../flash-attention/#try-it) (Intel GPU) or
[gated-deltanet](../gated-deltanet/#try-it) (NVIDIA GPU). An Intel NPU needs [more setup](../gated-deltanet/kernels/npu/#set-it-up), and we
haven't tested installing npunlock, OpenVINO and Intel's MoviTools from scratch. These are ready to run:

| Project | Chips |
|---|---|
| `log-linear-attention` | `cpu`, `rtx5060` |
| `flash-attention` | `cpu`, `intel` (the GPU) |
| `gated-deltanet` | `rtx5060`, `npu` (C kernels), `npu-graph` (OpenVINO graphs) |

The descriptions in [chips.toml](../chips.toml) are of our laptop. If your chip is a different one, `setup` says so. Change the description
first, because the agents rely on it. On another NVIDIA GPU, also change `sm_120` in the project's `task.toml`.

## Test a kernel you already have

Give it the same function as the plain kernel in the project's `kernels/` folder, then name your file. For Flash Attention on a CPU, in `flash-attention/`:

```
CHIP=cpu python -m pytest tests --impl my_kernel.cpp             # the exact tests
CHIP=cpu python -m bench.bench_cpu --impl my_kernel.cpp pytorch v0    # the race
```

For an Intel GPU use `CHIP=intel` and `bench.bench_intel`. For an NVIDIA GPU use `CHIP=nvidia` and `bench.bench`, and put the file in `kernels/nvidia/` if it
uses our `common.h`.

## Let agents tune a kernel

Open the repo in your coding agent and ask for what you want. It follows [AGENTS.md](../AGENTS.md) and starts a new agent for each round. Or let the loop start the agents itself, with any command that takes a prompt at the end:

```
python loop/loop.py run log-linear-attention cpu --name first --agent "<command>"
```

We tested both ways of working with Claude Code only. For `--agent`, we tested the loop's side with a stand-in, not with a real agent.

| You want to | Ask your agent | Or run |
|---|---|---|
| **Tune a kernel** | "Tune log-linear-attention on my CPU" | `python loop/loop.py run log-linear-attention cpu --name first` |
| **Take a kernel to another chip** | "Take the Intel GPU's flash-attention kernel to my CPU" | `python loop/loop.py port flash-attention --from intel --to cpu --name moved` |
| **See every try** | "Show me the report" | `python loop/report.py work/first` |
| **Keep the lessons** | "Add the lessons to the knowledge base" | `python loop/knowledge.py merge work/first` |
| **Read the lessons** | "What have the agents learned?" | `python loop/knowledge.py page` |
| **Add a chip or a kernel** | "Add my chip to flash-attention" | [Start from the template](../template/) |

`run` prints what to do next, and you run it again after each round. `port` hands the agents the finished kernel from
the other chip and the lessons in your knowledge base that fit. A round used 160,000 to 1 million new tokens in five rounds we measured, and up to 2.1 million with `--long`. The agents' code
runs on your computer as you, [without a sandbox](../loop/#safety).
