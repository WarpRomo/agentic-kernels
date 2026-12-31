"""Stands in for an agent, so the loop can be tested without one: python fake_agent.py <plan>

The plan is a file with one line per round, each a list of moves: a number hands in a kernel that is
that many times faster, `wrong` one that gives wrong answers, `broken` one that doesn't compile,
`use:<id>` names a lesson for the next try, `peek` looks outside the folder, `leave` stops early.
"""

import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

LOOP = Path(__file__).resolve().parent.parent / "loop.py"
folder, plan = Path.cwd(), Path(sys.argv[1])
count = 0


def say(name, **given):
    """One line of a transcript, the way Claude Code writes them."""
    global count
    count += 1
    usage = dict(input_tokens=100, output_tokens=10, cache_read_input_tokens=5000)
    call = dict(type="tool_use", name=name, input=given)
    message = dict(id=f"m{count}", usage=usage, content=[call])
    when = datetime.now(timezone.utc).isoformat()
    print(json.dumps(dict(type="assistant", timestamp=when, message=message)), flush=True)


def loop(command):
    done = subprocess.run(
        [sys.executable, str(LOOP), command, str(folder)],
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout


def main():
    lines = plan.read_text().splitlines()
    plan.write_text("\n".join(lines[1:]))
    kernel = next(folder.glob("kernel.*"))
    given = json.loads((folder / "job.json").read_text())["lessons"]
    say("Read", file_path=str(folder / "notes.md"))
    uses, mine = [], []
    for move in lines[0].split():
        if move == "leave":
            return
        if move == "peek":
            say("Read", file_path="/mnt/c/code/agent-kernels/README.md")
        elif move.startswith("use:"):
            uses.append(move[4:])
        else:
            tries = len(list(folder.parent.glob("attempts/*")))
            kernel.write_text(move + "\n" * (tries + 1))  # never the same file twice
            (folder / "try.json").write_text(json.dumps(dict(idea=f"Make it {move}", lessons=uses)))
            say("Bash", command=f"python {LOOP} try {folder}")
            answer = loop("try")
            if answer.startswith("Try "):
                mine.append(int(answer.split()[1]))
            uses = []
            time.sleep(0.01)
    new = [
        dict(
            kind="do",
            lesson="Do less.",
            why="It is less.",
            how="Skip it.",
            holds_when="Always.",
            tries=mine[-1:],
        )
    ]
    verdicts = [dict(id=x, verdict="carried over", note="It did.") for x in given]
    (folder / "lessons.json").write_text(json.dumps(dict(new=new, given=verdicts)))
    assert "Finished" in loop("finish"), loop("finish")


main()
