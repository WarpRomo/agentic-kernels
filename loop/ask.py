"""Questions that an agent can ask about the math of an idea, before it spends a try on it.

The answers come from agentic-compute-proofs. AGENT_KERNELS_PROOFS names a copy of it. Its search needs
NumPy. Its limits on rounding also need Lean. AGENT_KERNELS_PROOFS_PYTHON is another Python to run it with,
for example one on Windows.
"""

import ast
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ASKS = 4  # per round
SECONDS = 80  # it's short work for the lock, see attempt.alone


def tools():
    """The folder with the two tools, or None."""
    place = os.environ.get("AGENT_KERNELS_PROOFS")
    if not place:
        return None
    found = Path(place) / "tools"
    if not (found / "search.py").exists() or not (found / "rounding.py").exists():
        raise SystemExit(f"AGENT_KERNELS_PROOFS: there is no agentic-compute-proofs in {place}")
    return found


def guide(task):
    """How to write a question, in the tools' own words."""
    text = "# How to ask\n\nA question is a small Python file. Start it with a docstring that says in one line what you want to know.\n"
    if task.get("numbers"):
        text += f"\n**This chip:** {task['numbers']}\n"
    for name, title in [("search", "Is a shortcut wrong?"), ("rounding", "How far off can it be?")]:
        said = ast.get_docstring(ast.parse((tools() / f"{name}.py").read_text(encoding="utf-8")))
        said = "\n".join(x for x in said.splitlines() if "python tools/" not in x)
        text += f"\n## {title}\n\n{said}\n"
    return text


def kind(question):
    """Which tool a question is for, and its first line. Nothing in it is run here."""
    tree = ast.parse(question)
    made = {x.name for x in tree.body if isinstance(x, ast.FunctionDef)}
    about = (ast.get_docstring(tree) or "").strip().partition("\n")[0]
    if not about:
        return None, "Start the file with a docstring that says in one line what you want to know."
    if {"before", "after"} <= made:
        return "search", about
    if "kernel" in made:
        return "rounding", about
    return None, "Define `before` and `after`, or `kernel`. questions.md says how."


def answer(tool, file):
    """Returns (worked, what the tool says)."""
    python = os.environ.get("AGENT_KERNELS_PROOFS_PYTHON", sys.executable)
    script, more, seconds = tools() / f"{tool}.py", [], SECONDS
    paths = [str(script), str(file)]
    if python.endswith(".exe") and os.name != "nt":
        words = [["wslpath", "-w", p] for p in paths]
        paths = [
            subprocess.run(w, capture_output=True, text=True, check=True).stdout.strip()
            for w in words
        ]
    elif tool == "rounding" and not shutil.which("lake"):
        more = ["--quick"]
    try:
        done = subprocess.run([python, *paths, *more], capture_output=True, timeout=seconds)
    except subprocess.TimeoutExpired:
        return False, f"No answer after {seconds} seconds. Ask about a smaller part."
    said = (done.stdout or done.stderr).decode(errors="replace").strip().replace("\r", "")
    # an agent has no business in the tools' folder, so it isn't told where that is
    said = said.replace(paths[1], "your question").replace(
        paths[0][: -len(f"/tools/{tool}.py")], "the tool"
    )
    worked = done.returncode == 0 and not said.startswith("ERROR")
    return worked, said[-3000:]


def read_log(run):
    log = run / "questions.jsonl"
    return (
        [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines()]
        if log.exists()
        else []
    )


def notes(run):
    """What earlier agents asked, for the next one."""
    asked = [x for x in read_log(run) if x["counts"]]
    if not asked:
        return ""
    lines = [f"- {x['about']} **{x['answer'].splitlines()[0]}**" for x in asked]
    return "\n# Questions asked about the math\n\n" + "\n".join(lines) + "\n"
