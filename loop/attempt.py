"""Test one kernel, and time it if it passes. This is the only way an agent gets a result.

    python loop/attempt.py <the agent's folder>

The folder holds the agent's kernel and idea.txt. Tests, reference and benchmark always come from
the project itself, so an agent can't change them. Every attempt is logged, failures included.
A lock lets only one attempt use the GPU at a time.
"""

import argparse
import fcntl
import json
import math
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent.parent


def load_task(project, chip):
    return tomllib.loads((ROOT / project / "task.toml").read_text(encoding="utf-8"))[chip]


def read_log(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def run(command, folder, seconds=240, **names):
    """Returns (worked, last lines of output). A kernel that hangs is stopped."""
    words = [word.format(python=sys.executable, **names) for word in shlex.split(command)]
    try:
        done = subprocess.run(words, cwd=folder, capture_output=True, text=True, timeout=seconds)
    except subprocess.TimeoutExpired:
        return False, f"stopped after {seconds} seconds"
    output = (done.stdout + done.stderr).replace(f"{ROOT}/", "").replace(f"{sys.prefix}/", "")
    return done.returncode == 0, "\n".join(output.splitlines()[-25:])


def speed(results, new, old):
    """How many times faster `new` is than `old`: per case, and the geometric mean of those.
    Both ran back to back in every round, so comparing within a round cancels heat and clocks."""
    cases = {}
    for case in results:
        times = case["milliseconds"]
        cases[case["case"]] = median(a / b for a, b in zip(times[old], times[new]))
    return math.exp(sum(map(math.log, cases.values())) / len(cases)), cases


def attempt(folder):
    job = json.loads((folder / "job.json").read_text())
    task, project = load_task(job["project"], job["chip"]), ROOT / job["project"]
    log = folder.parent / "attempts.jsonl"
    with open(folder.parent / "gpu.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        used = sum(a["agent"] == job["agent"] and a["round"] == job["round"] for a in read_log(log))
        if used >= job["tries"]:
            return "No tries left. Write lesson.md and stop."
        start = project / task["start"]
        kept = folder.parent / "attempts" / f"{folder.name}-{used + 1}{start.suffix}"
        kept.parent.mkdir(exist_ok=True)
        shutil.copy(folder / f"kernel{start.suffix}", kept)
        for header in start.parent.glob("*.h"):  # the original ones
            shutil.copy(header, kept.parent)

        began, score, cases = time.time(), None, {}
        passed, output = run(task["check"], project, kernel=kept)
        if passed:
            with tempfile.TemporaryDirectory() as temporary:
                result = Path(temporary) / "result.json"
                timed, output = run(task["time"], project, kernel=kept, start=start, output=result)
                if timed:
                    results = json.loads(result.read_text())["results"]
                    score, cases = speed(results, str(kept), str(start))
        record = {
            "round": job["round"],
            "agent": job["agent"],
            "try": used + 1,
            "idea": (folder / "idea.txt").read_text(encoding="utf-8").strip().splitlines()[0],
            "passed": passed,
            "speed": score,  # compared with the starting kernel
            "cases": cases,
            "kernel": f"attempts/{kept.name}",
            "parent": job["parent"],
            "problem": None if score else output[-1500:],
            "seconds": round(time.time() - began, 1),
            "time": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        }
        with open(log, "a") as file:
            file.write(json.dumps(record) + "\n")
    left = f"{job['tries'] - used - 1} tries left."
    if score is None:
        return f"FAILED {'the timing' if passed else 'the tests'}. {left}\n{output}"
    lines = "\n".join(f"  {case}: {value:.3f}x" for case, value in cases.items())
    return f"Passed. {score:.3f}x the speed of the starting kernel. {left}\n{lines}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(attempt(parser.parse_args().folder.resolve()))
