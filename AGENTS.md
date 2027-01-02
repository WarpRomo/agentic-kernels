# Instructions for coding agents

**If your task is a `prompt.md` in a run's folder, stop reading here.** Do only what that file says.

This repo is a system in which agents write and tune kernels. The loop, the tests and the races are plain Python, and any coding agent can drive them. We tested it with Claude Code only.

| The user wants to | Do this |
|---|---|
| Make a kernel faster, or take one to another chip | [Tune a kernel with the loop](#tune-a-kernel-with-the-loop) |
| Use a finished kernel | [agentic_kernels/README.md](agentic_kernels/README.md) |
| Test their own kernel | [docs/setup.md](docs/setup.md#test-a-kernel-you-already-have) |
| Read what was learned | `python loop/knowledge.py page` for lessons about kernels, [loop/LEARNED.md](loop/LEARNED.md) for the loop |
| Change a kernel by hand | The `AGENTS.md` in that kernel's folder |

## Tune a kernel with the loop

You drive the loop, and a new agent does each round. The loop decides everything else: the prompt, whether a kernel is
right, how fast it is, what the next agent hears, and when to stop.

To tune one kernel on one chip:

1. Run `python loop/loop.py run <project> <chip> --name <new name>`, for example `log-linear-attention cpu`. It tests the
   starting kernel, then prints what to do.
2. Start one new agent with exactly the prompt it prints: a subagent without web tools if you can start those, or by command (see below). Add nothing: no hints, no opinions, no summary of earlier rounds.
3. When the agent has stopped, note its tokens with the command it printed. Give `--transcript` if your harness keeps a log of
   the agent. Tell the user about every line that starts with "Outside its folder".
   While it works, run `python loop/loop.py status <run folder>` every 15 minutes or so. An agent can hang on a command of its own. If
   it says so, look at what the agent is running, and tell the user before you stop anything.
4. Run the command from step 1 again. Repeat until it says it stopped.
5. Show the user the result, and ask if its lessons should go in the knowledge base: `python loop/knowledge.py merge <run folder>`.

If anything fails before the first agent starts, run `python loop/loop.py setup <project> <chip>`. It says what is missing.

**Agents by command:** with `--agent "<command>"` in steps 1 and 4, the loop starts an agent itself for each round, adds the prompt at the end of the command and waits. Then steps 2 and 3 fall away. The command has to run without
asking anything, for example `--agent "my-agent --non-interactive"`. The agent needs a shell and has to be able to edit files. It gets no sandbox from us.

For a long run, add `--long` in steps 1 and 4: more tries per agent, and a journal that the next one carries on. It uses far more tokens per round.

To take a kernel to another chip, use `python loop/loop.py port <project> --from <chip> --to <chip> --name <new name>` in steps 1 and 4.

To run the experiment, use `python loop/experiment.py run experiments/<file>.toml` in steps 1 and 4. It works through many runs. At the
end run `race` and then `report` with the same file. If an agent read something it shouldn't have, repeat that run with `redo`.

To add a chip or a kernel, follow [template/README.md](template/README.md), and run `setup` until it says `ready`.

Some coding agents give all subagents of a session one scratch folder. If yours does, set `AGENT_KERNELS_SCRATCH` to its path, as the loop sees it, in every
command. The loop then empties it before and after each agent, so keep no files of your own there.

Rules:
- Never write or fix a kernel or a lesson yourself, also not when an agent is stuck.
- If the loop itself has a bug, fix it in a general way and tell the user. In an experiment, start every arm again after that.
- A round used 160,000 to 1 million new tokens in five rounds we measured, and up to 2.1 million with `--long`. Ask the user before you go past the limits they gave.
- Nothing else may use the chip or many CPU cores while the loop is timing.

If your agent runs on Windows and the loop in WSL, set `AGENT_ON_WINDOWS=1` and `AGENT_PYTHON="wsl python"` (whatever starts Python in
WSL from Windows) in steps 1 and 4. The prompts then have Windows paths.
