---
name: tune-kernel
description: Run this repo's agent loop from your own coding agent. Use when someone asks to make a kernel faster on their chip, add a chip, or run the experiment on what carries over between chips.
---

Read [AGENTS.md](../../../AGENTS.md) in the repo's root and follow "Tune a kernel with the loop". It has all the steps and rules.

Only for Claude Code: start each round's agent as a subagent of the type `kernel-agent`, which has no web tools. All subagents of a session share one scratchpad, so set `AGENT_KERNELS_SCRATCH` as described there.
