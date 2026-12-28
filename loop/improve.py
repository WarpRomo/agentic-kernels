"""Let several AI agents improve a kernel in rounds.

    python loop/improve.py gated-deltanet rtx5060 --name my-run --agent claude

Each round, every agent gets its own folder, the best kernel so far and the lessons learned. The
agents work at the same time, but their kernels are tested and timed one by one (see attempt.py).
"""

import argparse
import json
import shlex
import shutil
import subprocess
import time

from attempt import ROOT, load_task, read_log
from attempt import run as run_command

# How to start an agent. The prompt is added at the end. To use another agent, add a line.
AGENTS = {
    "claude": "claude -p --output-format json --max-budget-usd 5 --strict-mcp-config "
    "--allowedTools Read Glob Grep Edit(./**) Write(./**) 'Bash({try_command})' --",
    "codex": "codex exec --json --sandbox workspace-write",
    "wait": None,  # start the agents yourself: give each one its prompt.md
}


def best_attempts(run, start):
    """Working kernels, fastest first, and at most one per agent and round. Then the start."""
    best = {}
    for attempt in read_log(run / "attempts.jsonl"):
        key = attempt["round"], attempt["agent"]
        if attempt["speed"] and attempt["speed"] > best.get(key, (0,))[0]:
            best[key] = attempt["speed"], run / attempt["kernel"]
    ranked = sorted(best.values(), key=lambda x: -x[0])
    return [x for x in ranked if x[0] > 1] + [(1.0, start)]


def write_notes(run, task, project):
    """Everything known so far: the project's own log, then each attempt and lesson of this run."""
    notes = "\n\n".join((ROOT / path).read_text(encoding="utf-8") for path in task["notes"])
    notes += "\n\n# Attempts in this run\n\n"
    for a in read_log(run / "attempts.jsonl"):
        result = f"{a['speed']:.3f}x" if a["speed"] else "failed"
        notes += f"- Round {a['round']}, agent {a['agent']}: {a['idea']} → {result}\n"
    for lesson in sorted(run.glob("round*/lesson.md")):
        notes += f"\n## Lessons from {lesson.parent.name}\n\n{lesson.read_text(encoding='utf-8')}\n"
    (run / "notes.md").write_text(notes, encoding="utf-8")


def prepare(run, args, task, round_, agent):
    """Make one agent's folder. The last agent builds on the runner-up, the others on the best."""
    project, start = ROOT / args.project, ROOT / args.project / task["start"]
    folder = run / f"round{round_}-agent{agent}"
    (folder / "reference").mkdir(parents=True)
    ranked = best_attempts(run, start)
    speed, parent = ranked[1 if agent == args.agents and len(ranked) > 2 else 0]
    shutil.copy(parent, folder / f"kernel{start.suffix}")
    shutil.copy(run / "notes.md", folder)
    for path in [*task["read"], *(p.relative_to(project) for p in start.parent.glob("*.h"))]:
        shutil.copy(project / path, folder / "reference")
    job = dict(project=args.project, chip=args.chip, round=round_, agent=agent, tries=args.tries)
    job["parent"] = parent.name
    (folder / "job.json").write_text(json.dumps(job))
    try_command = args.try_command.format(folder=folder)
    template = (ROOT / "loop" / "prompt.md").read_text(encoding="utf-8")
    prompt = template.format(
        goal=task["goal"],
        chip=task["chip"],
        angle=task["angles"][(agent - 1) % len(task["angles"])],
        folder=folder,
        suffix=start.suffix,
        parent_speed=speed,
        try_command=try_command,
        tries=args.tries,
    )
    (folder / "prompt.md").write_text(prompt, encoding="utf-8")
    return folder, prompt, try_command


def work(folders, args, run, round_):
    """Start the agents and wait until each has finished or run out of time."""
    started = []
    for folder, prompt, try_command in folders:
        if AGENTS[args.agent]:
            command = [w.format(try_command=try_command) for w in shlex.split(AGENTS[args.agent])]
            output = open(folder / "agent.json", "w")
            started.append(subprocess.Popen([*command, prompt], cwd=folder, stdout=output))
        else:
            print(f"Waiting for an agent: {folder / 'prompt.md'}", flush=True)
    end = time.time() + args.minutes * 60
    while time.time() < end:
        if started and all(p.poll() is not None for p in started):
            break
        if not started and all((folder / "lesson.md").exists() for folder, *_ in folders):
            break
        time.sleep(5)
    for process in started:
        if process.poll() is None:
            process.terminate()
    for folder, *_ in folders:  # Claude Code reports what it used
        output = folder / "agent.json"
        if args.agent == "claude" and output.exists() and output.read_text().startswith("{"):
            result = json.loads(output.read_text())
            usage = {"folder": folder.name, "usage": result.get("usage")}
            with open(run / "usage.jsonl", "a") as file:
                file.write(json.dumps(usage) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", help="a folder with a task.toml")
    parser.add_argument("chip", help="a section of that task.toml")
    parser.add_argument("--name", required=True, help="where to save: <project>/runs/<name>")
    parser.add_argument("--agent", choices=list(AGENTS), default="claude")
    parser.add_argument("--agents", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--tries", type=int, default=4, help="per agent and round")
    parser.add_argument("--minutes", type=float, default=60, help="time limit for a round")
    parser.add_argument("--try-command", default=f"python {ROOT}/loop/attempt.py {{folder}}")
    args = parser.parse_args()
    task = load_task(args.project, args.chip)
    passed, output = run_command(
        task["check"], ROOT / args.project, kernel=ROOT / args.project / task["start"]
    )
    if not passed:  # a broken setup, so don't spend agents on it
        raise SystemExit(f"The starting kernel fails its own tests:\n{output}")
    run = ROOT / args.project / "runs" / args.name
    run.mkdir(parents=True)
    for round_ in range(1, args.rounds + 1):
        write_notes(run, task, args.project)
        folders = [prepare(run, args, task, round_, a + 1) for a in range(args.agents)]
        work(folders, args, run, round_)
        speed, kernel = best_attempts(run, ROOT / args.project / task["start"])[0]
        print(f"Round {round_} done. Best so far: {speed:.3f}x, {kernel.name}", flush=True)
    write_notes(run, task, args.project)
    print("Quick timings are noisy. Time the best kernel again before you believe it.")


if __name__ == "__main__":
    main()
