"""What works on this computer, and what is missing.

    python loop/loop.py setup                              # every project on every chip found here
    python loop/loop.py setup template cpu                 # only one, for example a new one of yours

For each project and chip it checks the two .toml files, then compiles, tests and times the starting
kernel once, exactly as a run would.
"""

import re
import subprocess
import sys
import tomllib
from pathlib import Path

from attempt import ROOT, alone, command, load_task, run_command, time_kernels

CHIP_KEYS = ("about", "language", "suffix", "env")
TASK_KEYS = ("goal", "start", "read", "compile", "check", "time", "cases", "rounds")
KNOWN = {  # what a failure says -> what to do about it
    r"No module named '([\w.]+)'": "The Python package {} isn't installed.",
    r"nvcc not found": "nvcc, NVIDIA's compiler, isn't installed.",
    r"No such file or directory: '(g\+\+)'": "{} isn't installed. On Ubuntu: sudo apt install g++",
    r"(stopped after \d+ seconds)": "It was {}.",
}


def sections(path):
    return tomllib.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def projects():
    return sorted(p.parent.name for p in ROOT.glob("*/task.toml"))


def unfinished(project, chip):
    """What the two .toml files still lack, in words. Empty if a run could start."""
    chips, tasks = sections(ROOT / "chips.toml"), sections(ROOT / project / "task.toml")
    if not tasks:
        return [f"There is no {project}/task.toml. Start from a copy of template/."]
    found = []
    if chip not in chips:
        found.append(f"chips.toml has no section [{chip}]. Copy one and describe your chip.")
    if chip not in tasks:
        found.append(
            f"{project}/task.toml has no section [{chip}]. It needs at least a start kernel."
        )
    if found:
        return found
    task = tasks.get("all", {}) | chips[chip] | tasks[chip]
    for key in CHIP_KEYS + TASK_KEYS:
        if key not in task:
            where = "chips.toml" if key in CHIP_KEYS else f"{project}/task.toml"
            found.append(f"{where}: [{chip}] needs `{key}`.")
    for file in [task.get("start"), task.get("best"), *task.get("read", [])]:
        if file and not (ROOT / project / file).exists():
            found.append(f"{project}/task.toml names {file}, which doesn't exist.")
    if not found and Path(task["start"]).suffix != task["suffix"]:
        found.append(f"The starting kernel must end in {task['suffix']}, as chips.toml says.")
    return found


def find_chip(task):
    """(is it here, what the computer calls it). `find` in chips.toml prints the chip's name."""
    if "find" not in task:
        return True, ""
    try:
        words = command(task, "find")
        done = subprocess.run(words, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return False, ""
    return done.returncode == 0 and bool(done.stdout.strip()), done.stdout.strip()


def in_words(said):
    for pattern, words in KNOWN.items():
        if match := re.search(pattern, said):
            return words.format(*match.groups())
    return "\n    ".join(["It says:", *said.strip().splitlines()[-6:]])


def try_out(project, chip):
    """Returns (ok, words)."""
    if missing := unfinished(project, chip):
        return False, "\n  ".join(missing)
    task, folder = load_task(project, chip), ROOT / project
    here, name = find_chip(task)
    if not here:
        return False, "this chip wasn't found. " + task.get("setup", "")
    start = folder / task["start"]
    with alone():
        for step, words in (("compile", "doesn't compile"), ("check", "fails its tests")):
            worked, said = run_command(command(task, step, kernel=start), folder, task["env"], 600)
            if not worked:
                return False, f"{start.name} {words}. {in_words(said)} {task.get('setup', '')}"
        times, said = time_kernels(task, folder, [start], task["cases"][:1], 1)
    if times is None:
        return False, f"{start.name} can't be timed. {in_words(said)} {task.get('setup', '')}"
    text = f"ready. {start.name} compiles, gives right answers and can be timed"
    if name and task.get("called", name) not in name:
        text += f".\n  But chips.toml describes another chip than {name.splitlines()[0]}. Change "
        text += f"`about` and `called` in [{chip}] first, because agents rely on it"
    return True, text + "."


def setup(project=None, chip=None):
    """Prints a line for each project and chip. Returns whether anything can run."""
    worked = []
    for p in [project] if project else projects():
        chips = [chip] if chip else [c for c in sections(ROOT / p / "task.toml") if c != "all"]
        if not chips:
            print(f"--  {p}: " + unfinished(p, "?")[0])
        for c in chips:
            ok, words = try_out(p, c)
            worked.append(ok)
            print(f"{'ok' if ok else '--'}  {p} on {c}: {words}", flush=True)
    if any(worked):
        print("\nTo start: python loop/loop.py run <project> <chip> --name <a new name>")
    elif sys.version_info < (3, 11):
        print("Python 3.11 or newer is needed.")
    return any(worked)
