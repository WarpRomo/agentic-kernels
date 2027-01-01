---
name: tune-kernel
description: Run this repo's agent loop from your own coding agent. Use when someone asks to make a kernel faster on their chip, add a chip, or run the experiment on what carries over between chips.
---

You drive the loop, and a new subagent does each round. The loop decides everything else: the prompt, whether a kernel is
right, how fast it is, what the next agent hears, and when to stop.

To tune one kernel on one chip:

1. Run `python loop/loop.py run <project> <chip> --name <new name>`, for example `log-linear-attention cpu`. It tests the
   starting kernel, then prints what to do.
2. Start one new subagent with exactly the prompt it prints. Use the type `kernel-agent`, which has no web tools. Add nothing: no hints, no opinions, no summary of earlier rounds.
3. When the subagent has stopped, note its tokens with the command it printed. Give `--transcript` if your harness keeps a log of
   the subagent. Tell the user about every line that starts with "Outside its folder".
   While it works, run `python loop/loop.py status <run folder>` every 15 minutes or so. An agent can hang on a command of its own. If
   it says so, look at what the agent is running, and tell the user before you stop anything.
4. Run the command from step 1 again. Repeat until it says it stopped.
5. Show the user the result, and ask if its lessons should go in the knowledge base: `python loop/knowledge.py merge <run folder>`.

If anything fails before the first agent starts, run `python loop/loop.py setup <project> <chip>`. It says what is missing.

For a long run, add `--long` in steps 1 and 4: more tries per agent, and a journal that the next one carries on. It uses far more tokens per round.

To take a kernel to another chip, use `python loop/loop.py port <project> --from <chip> --to <chip> --name <new name>` in steps 1 and 4.

To run the experiment, use `python loop/experiment.py run experiments/<file>.toml` in steps 1 and 4. It works through many runs. At the
end run `race` and then `report` with the same file. If a subagent read something it shouldn't have, repeat that run with `redo`.

To add a chip or a kernel, follow [template/README.md](../../../template/README.md), and run `setup` until it says `ready`.

Claude Code gives all subagents of a session one scratchpad. Set `AGENT_KERNELS_SCRATCH` to its path, as the loop sees it, in every
command. The loop then empties it before and after each agent, so keep no files of your own there.

Rules:
- Never write or fix a kernel or a lesson yourself, also not when an agent is stuck.
- If the loop itself has a bug, fix it in a general way and tell the user. In an experiment, start every arm again after that.
- A round used 160,000 to 1 million new tokens in five rounds we measured, and up to 2.1 million with `--long`. Ask the user before you go past the limits they gave.
- Nothing else may use the chip or many CPU cores while the loop is timing.

If your agent runs on Windows and the loop in WSL, set `AGENT_ON_WINDOWS=1` and `AGENT_PYTHON="wsl python"` (whatever starts Python in
WSL from Windows) in steps 1 and 4. The prompts then have Windows paths.
