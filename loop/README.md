# The agent loop

One command lets several AI agents improve a GPU kernel. Each tries its own idea, every version has to pass the
tests before it's timed, and the best kernels and lessons go into the next round.

```
             ┌──────────── best kernels + lessons learned ◄───────────┐
             ▼                                                        │
   agent 1: less memory traffic ─┐                                    │
   agent 2: less waiting ────────┼──►  tests  ──►  timing  ──►  log every attempt
   agent 3: less math ───────────┘    (one kernel at a time on the GPU)
```

## Run it

```
python loop/improve.py gated-deltanet rtx5060 --name my-run --agent claude
python loop/report.py gated-deltanet/runs/my-run
```

You need Linux or WSL2, Python 3.11 or newer, the setup from the project's own README, and
[Claude Code](https://claude.com/claude-code), signed in. The second command draws the chart and the table.

**It uses your Claude plan.** By default that's 3 agents, 2 rounds and 4 tries each. Change it with `--agents`,
`--rounds` and `--tries`. Start with one agent and one round.

## How it works

1. `improve.py` checks that the starting kernel passes its tests. Then it makes a folder for each agent, with the best
   kernel so far, the lessons so far and an angle to work on.
2. The agents work at the same time. Each edits its own copy of the kernel.
3. To get a result, an agent runs `attempt.py`. That tests the kernel with the project's own tests, then times it
   against the starting kernel. A lock lets only one use the GPU at a time.
4. Every attempt is logged with its idea, its result and its code, including the failures.
5. When all agents are done, the next round starts from the best kernels. One agent gets the runner-up, so the
   loop doesn't put everything on one idea.

**Why the timings can steer it:** old and new kernels take turns, and each new timing is compared with the old one from the
same round. On the RTX 5060 an unchanged kernel scored 0.997x to 1.001x. The best kernel still has to be timed
again afterwards, because the best of many tries is partly luck.

## Use it for something else

- **Another kernel or chip:** add a `task.toml` to the project, like [this one](../gated-deltanet/task.toml). It says what the
  goal is, which kernel to start from, and how to test and time it.
- **Another agent:** add a line to `AGENTS` in `improve.py`. There's one for Codex, but I haven't tried it.
- **Your own agents:** with `--agent wait`, the loop writes each agent's `prompt.md` and waits until its `lesson.md` appears.

## Safety

The agents write code that runs on your computer, as you. Claude Code is only allowed to edit files in its own folder
and to run the attempt command, but a kernel file also holds ordinary C++ code, and that isn't sandboxed. A kernel that
hangs is stopped after 4 minutes.
