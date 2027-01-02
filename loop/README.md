# The agent loop and its knowledge base

Agents make a kernel faster on a chip, round by round, and write down what they learn. The lessons are kept with what was
measured, chip by chip, and given to the next agent, also on a different chip.

[What each run taught us about the loop](LEARNED.md), and what we changed because of it.

```
                    lessons, with what was measured on each chip
             ┌──────────────────────────────────────────────────────┐
             ▼                                                      │
     one new agent  ──►  compile  ──►  tests  ──►  timing  ──►  every try is logged
             ▲                                                      │
             └──────────────── the best kernel so far ◄─────────────┘
```

## Run it with your own coding agent

You need Linux or WSL2, Python 3.11 or newer, and the setup from the project's own README. Agents start in one of two ways:

- **Your coding agent drives the loop.** Open this repo in it and ask it to tune a kernel on your chip. It follows [AGENTS.md](../AGENTS.md) and starts one new agent per round. We did all our rounds this way, with Claude Code. Other coding agents are
  untested.
- **The loop starts them by command,** with `--agent "<command>"`. The prompt is added at the end. Tested with a stand-in, not with a real agent.

Either way, it uses up tokens of your plan.

```
python loop/loop.py setup                                         # what works here, and what is missing
python loop/loop.py run log-linear-attention cpu --name first     # what to do next, again and again
python loop/report.py work/first                                  # a page with every try
python loop/knowledge.py merge work/first                         # keep the lessons
python loop/knowledge.py page                                     # read them, in knowledge.md
python loop/loop.py port flash-attention --from intel --to cpu --name moved
```

`port` takes one kernel to another chip. Agents there start from the plain kernel, and get the fast one and the lessons that fit to read.

`python loop/loop.py status work/first` says how far a run is, and if its agent has been silent for too long.

`--give nothing`, `kernel`, `lessons` or `both` chooses what agents start with: finished kernels from other chips, lessons, or
neither.

## What agents can do besides a try

- **Running time:** no limit, or `--minutes <number>` for the tests and timings of all rounds together. Waiting for a quiet computer is free, and so is a timing that something else spoiled. A try that has begun may finish.
- **Quick looks:** 8 per round, or `--looks <number>`. A look times one size against the best kernel so far, in about 15 seconds here plus any waiting. Its answers
  aren't checked, so an agent can leave a part out to see what it costs. A look can't make a new best.
- **Questions about the math:** 4 per round, or `--asks <number>`. Before an agent spends a try on a shortcut, it can ask if the shortcut is always right, or how far off rounding can make it. The
  answer comes in seconds from [agentic-compute-proofs](https://github.com/WarpRomo/agentic-compute-proofs): an input that breaks the idea, or a limit on the error. Questions are on if `AGENT_KERNELS_PROOFS` names a copy of
  that project. Limits need Lean there. Without it, agents only hear the worst error that a search found. Every question is saved with its answer, and the next agent sees both. In an experiment, `asks` holds for all sides.
- **Sweeps:** `look --sweep "M=4,6,8,10"` times up to six values of one number of the kernel, and counts as one look. Agents once [left 10% behind](LEARNED.md) because they never tried another number.
- **What became of the registers:** looks and tries also show what the project's `report` command says. That is registers per lane on an NVIDIA GPU, bytes that didn't fit in
  registers on an Intel GPU, vector instructions that use the stack on a CPU, and steps and stack on the NPU.
- **Why an answer is wrong:** if the project has a `why` command, the loop runs it on every try with wrong answers and passes on what it finds. For NPU graphs, it says if the same graph is right on the
  processor, and which line's step goes wrong on the NPU.
- **Known faults:** `faults` in `chips.toml` lists what a chip's own tools get wrong. Every agent gets them, also with `--give nothing`.
- **Long runs:** `--long` gives each agent 10 tries, 40 looks and a journal. The next agent carries on from the journal. [What one such run taught us](LEARNED.md).

## The knowledge base

Everything is in `loop/knowledge.json`, one list of lessons. It's yours: a new copy of this repo starts without one. **Agents write the words, the loop writes the numbers.**

| Part | Written by | |
|---|---|---|
| `kind`, `lesson`, `why`, `how`, `holds_when` | the agent | Do or avoid what, why it works, how to do it step by step, and when it should hold on another chip. No code |
| `evidence` | the loop | Every try that used the lesson: chip, gain, and helped, no effect, hurt or wrong answers |
| `verdicts` | later agents | Carried over, did not carry over, or misled |

A lesson also shows its **status**, which the loop works out from the evidence of *other* runs than the one it comes from:

| Status | When |
|---|---|
| seen in one run only | Nobody else has tried it |
| repeated on the same chip, held on another chip | It helped again, with the number of tries |
| did not help again | Later tries used it without a gain. It still goes to agents, but last, and with that warning |
| a warning from one run | It says what to avoid. Tries that heed it can't test it |

If the same tries rest on several lessons, each says so, because the gain can't be split between them.

- **Gain** compares a try with the best one before it in the same run. Less than 3% either way counts as no effect. A try can change more
  than one thing, so a gain isn't proof that one lesson caused it.
- An agent gets the lessons about its kernel from every chip, and those about its chip from every kernel, 24 at most. The ones with the
  largest measured change come first.

- If a run's results turn out to be wrong, put the reason in a file `do-not-merge.txt` in its folder. Its lessons then can't get into
  the knowledge base.

## What the loop checks

- A kernel is timed only after it passes the project's tests. Tests and benchmark come from the project, so an agent can't change them.
- The new kernel, the best one so far, an exact copy of that best and the plain one take turns, and times are only compared within the
  same round. If the new one is within 10% of the best, they are timed again in two fresh starts, and the median of the three decides.
  The same code can differ by a few percent between starts, so one lucky start shouldn't make a kernel the best.
- **A new best has to beat the best one by more than its exact copy did,** and by at least 1%. The copy shows how far off that
  race is, on that chip, on that day. It is built from the same file, so it can't show what a different place in memory would do.
- On a CPU, a kernel's turn lasts at least 50 ms, after 20 ms that don't count, and kernels over 10 times slower than the fastest take
  their turns apart. The plain kernel can run on one core for a second, and the other cores sleep meanwhile. When it took turns with
  fast kernels that got one short call each, they mostly measured the cores waking up: an exact copy of a kernel came out anywhere from
  0.86x to 1.19x as fast. Now copies usually agree within 2%, averaged over
  the sizes, and 5.4% apart in the worst start. Single sizes vary more.
- Log-Linear Attention's CPU tests and the template also look for threads that wait for each other forever. In our trial, three kernels passed every
  other test and then hung in the timing. The test calls a kernel for a while, also with more threads than cores, and fails all three of
  them, every time in four attempts each.
- A kernel that would become the best also has to pass hidden checks, if the project has them (`hidden` in `task.toml`). The agents
  never see them. A kernel can pass every test it was tuned on and still be wrong elsewhere. One that fails doesn't count. Its agent and the
  later ones only read that it gives wrong answers in a case their tests don't have.
- Later agents get the code of all earlier tries in the run, and the reason a wrong one failed.
- A kernel that doesn't compile doesn't use up a try, up to 3 times per try. Wrong answers do. Handing in an unchanged kernel costs
  nothing and isn't timed.
- Agents may not use the web, this repo or other runs. The [agent type](../.claude/agents/kernel-agent.md) for Claude Code has no web
  tools, but it does have a shell. So with a transcript, the loop also lists every tool call that left the agent's folder or could go
  online, in its commands and in the scripts it writes. A run where that happened should be repeated. This is a check and not a wall: a
  script that puts a path together piece by piece gets past it. The transcript also gives the tokens per try.
- **Agents can't read each other's leftovers.** Some harnesses give all subagents one scratch folder. Name it in `AGENT_KERNELS_SCRATCH`, and
  the loop moves everything in it away before and after each agent. Use a folder that nothing else needs, and one run at a time. An
  experiment doesn't start until this is set (`none` if there is no such folder), and it stops when an agent left its folder, until someone
  has looked at the log and used `accept` or `redo`.
- It waits while a game or another program is using the computer, and times again if one starts in the middle. Linux can't see the
  Windows side of WSL, so there [AGENT_KERNELS_BUSY](quiet.py) can name a command that prints how busy it is, in percent.
- One lock keeps two timings from running at once. `AGENT_KERNELS_LOCK` can point at another program's lock. While the loop waits for a quiet
  computer, it lets go of the lock. Quick looks and questions only wait for the job that is running, not for a whole line of long ones.

## The experiment

**Built, but only tried out in a small trial that can't compare anything, so there are no results.** Before a planned second one, a check [showed there was nothing to gain](LEARNED.md). [experiment.py](experiment.py) compares four arms on a new chip. Agents get lessons from other chips, their finished kernels, both, or
neither. Everything else is the same. Runs have meaningless names and a random order, and at the end all best kernels race together,
half of the time at sizes no agent was told about.

- Every repeat has its own source run, so the result doesn't hang on one lucky knowledge base. Or all repeats get one finished kernel and its lessons, named in the file.
- First check that there's room: one run with nothing. If it gets close to your best kernel, help can't show.
- The experiment's file names the main comparisons before anything runs. The others are only exploratory.
- The report has every run, the ratio for each source, and an exact permutation test. With one run per arm it doesn't compare the arms at all.

## Add a chip or a kernel

[template/](../template/) is a small project that runs as it is. Copy it for a new kernel, and replace one part after the other. It also
lists what a new chip needs. `python loop/loop.py setup <project> <chip>` says what is still missing.

- **Check the timing first:** race a *fast* kernel against an exact copy of itself, with the plain one in the same race. The gap between
  the copies is the smallest gain you can trust. The plain kernel against itself doesn't show it.

## Safety

The agents write code that runs on your computer, as you, and it isn't sandboxed. A kernel that hangs is stopped after 5 minutes in the tests
and after at most 20 while it's timed. Each run sets that second limit from how long its starting kernel takes, and it is
never below 5 minutes.

`python -m pytest loop/tests` tests the loop with a stand-in for the agent.
