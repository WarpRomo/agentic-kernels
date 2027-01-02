"""The loop: agents make a kernel faster on a chip, round by round, and write down what they learn.

    python loop/loop.py run flash-attention cpu --name first

Your own coding agent drives it. The command prints what to do next: start one new subagent with
the prompt it made, note its tokens, and run the same command again. A run is a folder, and
everything is read back from it, so an interrupted run carries on where it was.
"""

import argparse
import fcntl
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

import ask
import knowledge
import quiet
import setup
from attempt import (
    LONGEST,
    ROOT,
    WORK,
    alone,
    attempt,
    best_of,
    command,
    compile_test_time,
    counted,
    load_task,
    look,
    now,
    over,
    question,
    read,
    read_log,
    run_command,
    running_time,
    write,
)

HERE = Path(__file__).resolve()
PATIENCE = 2  # rounds in a row without a gain, then the run stops
LONG = dict(tries=10, looks=40)  # per round, for `run --long`
GIVE = ("nothing", "kernel", "lessons", "both")


def shown(path):
    """A path the way the agent sees it. AGENT_ON_WINDOWS is for agents outside of WSL."""
    if not os.environ.get("AGENT_ON_WINDOWS"):
        return str(path)
    done = subprocess.run(["wslpath", "-w", str(path)], capture_output=True, text=True, check=True)
    return done.stdout.strip()


# ---- a run


def create(
    run,
    project,
    chip,
    rounds,
    tries,
    patience,
    lessons=(),
    kernels=(),
    looks=0,
    journal=False,
    asks=0,
    minutes=0,
):
    """Make a run's folder. lessons: what the agents get to know. kernels: [(chip, file)]."""
    if missing := setup.unfinished(project, chip):
        raise SystemExit("\n".join(missing))
    task = load_task(project, chip)
    if asks and not ask.tools():
        raise SystemExit("Questions need AGENT_KERNELS_PROOFS, a copy of agentic-compute-proofs.")
    usual, task["rounds"] = task["rounds"], 1  # only to see that it works
    start = ROOT / project / task["start"]
    print(f"Testing the starting kernel, {start.name}.", flush=True)
    with alone():
        clock = time.time()
        kind, *_, problem = compile_test_time(task, ROOT / project, start, start)
        clock = time.time() - clock
    if kind != "ok":  # a broken setup, so don't spend agents on it
        raise SystemExit(f"The starting kernel fails ({kind}):\n{problem}")
    run.mkdir(parents=True)
    for other, path in kernels:
        folder = run / "kernels" / other
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copy(path, folder / f"kernel{path.suffix}")
        for header in (ROOT / project / load_task(project, other)["start"]).parent.glob("*.h"):
            shutil.copy(header, folder)
    knowledge.save(list(lessons), run / "given.json")
    knowledge.save(list(lessons), run / "lessons.json")
    about = dict(project=project, chip=chip, rounds=rounds, tries=tries, patience=patience)
    about |= dict(looks=looks, journal=journal, asks=asks, minutes=minutes)
    # One round of the start took `clock`, tests included. Far more than that means a kernel hangs
    about["longest"] = round(min(LONGEST, max(300, usual * clock)))
    code = [p.read_text(encoding="utf-8") for p in run.glob("kernels/*/*")]
    about["extra_letters"] = len(knowledge.write(lessons)) + sum(map(len, code))
    write(run / "run.json", about | dict(began=now()))


def best(run):
    """(speed, file) of the fastest kernel so far. The start counts as 1."""
    about = read(run / "run.json")
    task = load_task(about["project"], about["chip"])
    return best_of(run, read_log(run), ROOT / about["project"] / task["start"])


def folders(run):
    return sorted(run.glob("round-*"))


def rounds_done(run):
    return [read(f / "round.json") for f in folders(run) if (f / "round.json").exists()]


def used_by(record):
    """New tokens of a round: read for the first time or loaded again after a wait, and written. Your
    coding agent's own number can leave out most of that, so its log counts if there is one."""
    total = record.get("transcript", {}).get("total", {})
    return max(record["tokens"] or 0, total.get("new", 0) + total.get("written", 0))


def why_stop(run, max_tokens=0):
    about, done = read(run / "run.json"), rounds_done(run)
    if len(done) >= about["rounds"]:
        return f"{len(done)} rounds done"
    if done and over(run, about):
        return f"the {about['minutes']} minutes of running time are used up"
    if about["patience"] and len(done) >= about["patience"]:
        if not any(r["gained"] for r in done[-about["patience"] :]):
            return f"{about['patience']} rounds in a row brought nothing"
    if max_tokens and any(r["tokens"] is None and not r.get("transcript") for r in done):
        return "a round's tokens are unknown, so the token limit can't be kept"
    if max_tokens and done:
        used = [used_by(r) for r in done]
        if sum(used) + max(used) > max_tokens:
            return "another round like the biggest one would pass the token limit"
    return None


def reason(attempt):
    """What says most about what went wrong: which test failed, and pytest's first reason."""
    lines = [x.strip() for x in (attempt["problem"] or "").splitlines() if x.strip()]
    failed = [x.split("::")[-1].split("[")[0] for x in lines if x.startswith("FAILED")][-1:]
    why = [x[2:] for x in lines if x.startswith("E ")][:1]
    said = failed + why or lines[-1:] or ["no message"]
    return ": ".join(" ".join(x.split()) for x in said)[:300]


def notes(run):
    """notes.md: this run's tries and the lessons. Returns the text and the lessons' ids."""
    log, lessons = read_log(run), knowledge.load(run / "lessons.json")
    text = "# Tries so far\n\n"
    if not log:
        text += "None yet.\n"
    for a in log:
        if a["kind"] == "compile":
            continue
        result = f"{a['speed']:.2f}x" if a["speed"] else f"wrong: {reason(a)}"
        if a.get("hidden") == "FAILED":
            result += (
                ", but it gives wrong answers in a case your tests don't have, so it doesn't count"
            )
        text += f"- Try {a['number']}: {a['idea']} ({result})\n"
        if a.get("why"):
            text += "".join(f"  {line}\n" for line in a["why"].splitlines())
    kept = [a for a in log if a["kept"]]
    if kept:
        top = kept[-1]
        text += (
            f"\nThe best is try {top['number']}. Where its time goes, and the speedup so far:\n\n"
        )
        text += "".join(
            f"- {c}: {top['milliseconds'][c]:.2f} ms, {x:.2f}x\n" for c, x in top["cases"].items()
        )
    about = read(run / "run.json")
    if faults := load_task(about["project"], about["chip"]).get("faults"):
        text += "\n# Known faults of this chip's tools\n\nMeasured here, with small examples. Avoid them.\n\n"
        text += "".join(f"- {x}\n" for x in faults)
    text += ask.notes(run)
    if lessons:
        text += "\n# Lessons\n\nEach has what was measured on each chip. The chip and the "
        text += "starting kernel may differ from yours, so judge if a lesson fits.\n\n"
        text += knowledge.write(lessons)
    return text, [x["id"] for x in lessons]


def next_round(run):
    """Make the next agent's folder, with its prompt."""
    about = read(run / "run.json")
    task, project = load_task(about["project"], about["chip"]), ROOT / about["project"]
    number = len(folders(run)) + 1
    folder = run / f"round-{number}"
    (folder / "reference").mkdir(parents=True)
    speed, kernel = best(run)
    shutil.copy(kernel, folder / f"kernel{task['suffix']}")
    for path in [project / p for p in task["read"]] + [
        *(project / task["start"]).parent.glob("*.h")
    ]:
        shutil.copy(path, folder / "reference")
    extra = ""
    if (run / "kernels").exists():
        shutil.copytree(run / "kernels", folder / "other-chips")
        extra = "\n- `other-chips/`: fast kernels for the same job on other chips, one folder per "
        extra += "chip. Take what fits this chip."
    earlier = [a for a in read_log(run) if a["kind"] != "compile"]
    if earlier:
        (folder / "tries").mkdir()
        for a in earlier:
            shutil.copy(run / a["kernel"], folder / "tries")
        extra += (
            "\n- `tries/`: the code of every earlier try, by number, also of those that failed."
        )
    if about.get("journal"):
        before = [f / "journal.md" for f in folders(run)[:-1] if (f / "journal.md").exists()]
        said = before[-1].read_text(encoding="utf-8") if before else "# Journal\n\nEmpty so far.\n"
        (folder / "journal.md").write_text(said, encoding="utf-8")
        extra += (
            "\n- `journal.md`: what the agents before you measured, suspect and would try next."
        )
        extra += " **Keep it up to date after every try and look:** the agent after you only knows "
        extra += "what is in it. Shorten what is settled."
    if about.get("asks"):
        (folder / "questions.md").write_text(ask.guide(task), encoding="utf-8")
    text, ids = notes(run)
    (folder / "notes.md").write_text(text, encoding="utf-8")
    what = "earlier tries, and lessons measured on this and other chips."
    if task.get("faults"):
        what = "known faults of this chip's tools, " + what
    fill = dict(about=task["about"], language=task["language"], goal=task["goal"], speed=speed)
    fill |= dict(folder=shown(folder), suffix=task["suffix"], extra=extra, tries=about["tries"])
    fill |= dict(notes=what if ids else what.partition(", and")[0] + ".", inside=folder)
    fill |= dict(command=f"{os.environ.get('AGENT_PYTHON', sys.executable)} {HERE}")
    fill |= dict(looks=looks_text(about, task, fill["command"], folder))
    fill["looks"] += asks_text(about, fill["command"], folder)
    if about.get("minutes"):
        fill["looks"] += (
            f"\n**Time.** All agents of this run together have {about['minutes']} minutes of tests and timings, "
            f"and {running_time(run) / 60:.0f} are used. Waiting is free. When they're used up, nothing runs any more.\n"
        )
    prompt = (HERE.parent / "prompt.md").read_text(encoding="utf-8").format(**fill)
    (folder / "prompt.md").write_text(prompt, encoding="utf-8")
    write(folder / "job.json", dict(round=number, lessons=ids, began=now()))
    return folder


def looks_text(about, task, base, folder):
    if not about.get("looks"):
        return ""
    sizes = ", ".join(f'"{c}"' for c in task["cases"])
    text = "\n**Quick looks.** To find out where the time goes, or if an idea is worth a try, run "
    text += f"`{base} look {folder} --case {shlex.quote(task['cases'][0])}`. It times `kernel"
    text += f"{task['suffix']}` at one size against the best so far"
    text += ", and says what the compiler did with it" if "report" in task else ""
    text += f". You have {about['looks']} looks. They aren't tries: nothing is tested exactly, and "
    text += (
        "only a try can make a new best. You may also look at kernels that leave a part out, to "
    )
    text += f"see what that part costs. Sizes: {sizes}.\n\n"
    text += (
        '**Sweep your numbers.** With `--sweep "M=4,6,8,10"` one look times up to six values of a '
    )
    text += "number that your kernel sets in one place, such as `#define M 6`. Sweep each "
    text += (
        "number that matters before your last try, at every kind of size where the best value can "
    )
    text += "differ, and go past the best one on both sides.\n"
    return text


def asks_text(about, base, folder):
    if not about.get("asks"):
        return ""
    return f"""
**Questions about the math.** If you aren't sure that an idea is always right, or how far off rounding can make it, ask before
you spend a try. Write a small question file, as `questions.md` says, and run `{base} ask {folder} question.py`. The answer comes in
seconds: an input that breaks the idea, or a limit on the error. You have {about["asks"]} questions. They aren't tries. Finding
nothing wrong is no proof, and an answer is about what you wrote in the question, not about your kernel's code.
"""


def finish(folder):
    """An agent says it's done. Returns what is still missing, or takes its lessons in."""
    run, job = folder.parent, read(folder / "job.json")
    if (folder / "finished.json").exists():
        return "This round is already over."
    mine = [a for a in read_log(run) if a["round"] == job["round"]]
    try:
        written = read(folder / "lessons.json")
        found = knowledge.problems(written, [a["number"] for a in mine], job["lessons"])
    except (OSError, ValueError, TypeError, AttributeError, KeyError) as error:
        found = [f"lessons.json can't be read: {error!r}"]
    if found:
        return "Not finished yet:\n" + "\n".join(f"- {x}" for x in found)
    about = read(run / "run.json")
    lessons = knowledge.load(run / "lessons.json")
    where = (about["project"], about["chip"], run.name)
    new = knowledge.add(lessons, written, mine, *where)
    knowledge.save(lessons, run / "lessons.json")
    write(folder / "finished.json", dict(new=new, time=now()))
    return f"Finished. {len(new)} new lessons saved."


def scratch():
    """A folder that the harness gives to all its agents alike, so one could read what another left.
    AGENT_KERNELS_SCRATCH names it. "none" says there is no such folder."""
    place = os.environ.get("AGENT_KERNELS_SCRATCH")
    return None if place in (None, "", "none") else Path(place)


def empty_scratch(run, name):
    """Move everything in the shared scratch folder to the run, away from the next agent."""
    if not scratch() or not (found := sorted(scratch().iterdir())):
        return []
    kept = run / "left-behind" / name
    kept.mkdir(parents=True, exist_ok=True)
    for file in found:
        shutil.move(file, kept / file.name)
    return [f.name for f in found]


def begin(folder):
    """Just before an agent starts. Asking again while it works must not take its files away."""
    job = read(folder / "job.json")
    if "scratch" not in job:
        empty_scratch(folder.parent, f"before-{folder.name}")
        write(folder / "job.json", job | dict(scratch=str(scratch() or "")))
    quiet.wait()


def close(folder, tokens, transcript=None):
    """Write down how a round went, once its agent has stopped. From here on it counts."""
    run, job = folder.parent, read(folder / "job.json")
    if (folder / "round.json").exists():
        raise SystemExit("This round is already closed.")
    mine = [a for a in read_log(run) if a["round"] == job["round"]]
    record = dict(round=job["round"], tokens=tokens if tokens >= 0 else None)
    record |= dict(tries=len(counted(mine)), finished=(folder / "finished.json").exists())
    if checked := [a for a in mine if a.get("hidden")]:
        record["hidden"] = [
            dict(kernel=Path(a["kernel"]).name, result=a["hidden"], said=a.get("hidden_said", ""))
            for a in checked
        ]
        for x in record["hidden"]:
            print(f"Hidden checks, for you and not for the agents: {x['kernel']} {x['result']}")
    gains = [a["gain"] or 0 for a in mine if a.get("hidden") != "FAILED"]
    record |= dict(gained=any(x >= knowledge.NOTICEABLE for x in gains))
    if transcript:
        steps = read_transcript(transcript)
        record["made_with"] = made_with(transcript)
        record["transcript"] = dict(
            total=spent(steps), per_try={a["number"]: spent(steps, a["ended"]) for a in mine}
        )
        record["outside"] = outside(steps, folder, job.get("scratch"))
        for call in record["outside"]:
            print(f"Outside its folder: {call}")
        shutil.copy(transcript, folder / "transcript.jsonl")
    record["left_behind"] = empty_scratch(run, folder.name)
    if not record["finished"]:
        print("The agent stopped without lessons. The round counts, but nothing was learned.")
    write(folder / "round.json", record | dict(began=job["began"], ended=now()))


def hidden_words(run):
    """What the hidden checks say about a run, for its end."""
    log, about = read_log(run), read(run / "run.json")
    failed = [str(a["number"]) for a in log if a.get("hidden") == "FAILED"]
    text = f"Fast, but failed the hidden checks: try {', '.join(failed)}. " if failed else ""
    if "hidden" not in load_task(about["project"], about["chip"]):
        return text + "This project has no hidden checks for this chip."
    if any(a["kept"] for a in log):
        return text + "The best kernel passed the hidden checks."
    return text + "No new best passed them, so the start stays."


def status(run, transcript=None):
    """One line on how far a run is. An agent can hang on a command of its own, and then nothing
    else would show it. With the agent's log it also says how many tokens it has used."""
    about, (speed, _) = read(run / "run.json"), best(run)
    text = ""
    if transcript:
        total = spent(read_transcript(transcript))
        text = f"{total['new'] + total['written']:,} new tokens used by this agent. "
    text += (
        f"{len(rounds_done(run))} of {about['rounds']} rounds done, best {speed:.2f}x the start."
    )
    for folder in folders(run):
        if (folder / "round.json").exists() or not (folder / "job.json").exists():
            continue
        job = read(folder / "job.json")
        tries = len(counted([a for a in read_log(run) if a["round"] == job["round"]]))
        text += f" {folder.name}: {tries} of {about['tries']} tries used, "
        with open(folder / "try.lock", "a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return text + "and one is running or waiting for a quiet computer."
        files = [f for f in folder.rglob("*") if f.is_file() and f.name != "try.lock"]
        still = (time.time() - max(f.stat().st_mtime for f in files)) / 60
        text += f"none running, nothing written for {still:.0f} minutes."
        if still > 15:
            text += " Look at the agent: it may be stuck."
    return text


# ---- transcripts: what an agent spent, and what it looked at


def read_transcript(path):
    """(seconds, usage, tool calls) per message, from Claude Code's log of an agent."""
    from datetime import datetime

    messages = {}
    for text in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            line = json.loads(text)
            if line["type"] != "assistant":
                continue
            message, when = line["message"], line.get("timestamp")
        except (ValueError, KeyError, TypeError):
            continue
        at = datetime.fromisoformat(when.replace("Z", "+00:00")).timestamp() if when else 0
        old = messages.get(message.get("id"), (at, {}, []))
        content = message.get("content") if isinstance(message.get("content"), list) else []
        calls = [(c.get("name"), c.get("input")) for c in content if c.get("type") == "tool_use"]
        messages[message.get("id")] = (old[0], message.get("usage") or old[1], old[2] + calls)
    if not messages:
        raise SystemExit(f"{path} has no messages from an agent. Is it the right file?")
    return list(messages.values())


def made_with(path):
    """The models and the version of Claude Code in an agent's log, by their full names."""
    found = dict(model=set(), version=set())
    for text in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            line = json.loads(text)
            if line["type"] == "assistant":
                found["model"].add(line["message"].get("model"))
                found["version"].add(line.get("version"))
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
    return {name: sorted(x for x in values if x) for name, values in found.items()}


def spent(steps, until=None):
    """New text read, text written, and text read again from the cache, up to a moment."""
    total = dict(new=0, written=0, again=0)
    for at, usage, _ in steps:
        if until is None or at <= until:
            total["new"] += usage.get("input_tokens") or 0
            total["new"] += usage.get("cache_creation_input_tokens") or 0
            total["written"] += usage.get("output_tokens") or 0
            total["again"] += usage.get("cache_read_input_tokens") or 0
    return total


# An absolute path, or one that goes up or home. Not a division, a comment or a web address.
PLACE = re.compile(
    r"(?<![\w.:/<*)-])(?:[a-z]:/|/(?=[a-z])|~/|(?:[\w.-]+/)*\.\.(?=/|\s|$))[^\s\"';|)]*"
)

# Tools that stay on this computer. Any other one is reported: web search, a browser, more agents.
LOCAL = set("Read Write Edit Glob Grep Bash PowerShell".split())
LOCAL |= set("Monitor BashOutput KillShell TaskOutput TaskStop TodoWrite ToolSearch".split())
ONLINE = re.compile(  # in a shell command
    r"https?://|github|urllib|import requests|import socket"
    r"|\b(?:curl|wget|git|gh|ssh|scp|pip|iwr|irm|invoke-webrequest|invoke-restmethod)\b"
)

# Ways out of a folder that don't name a place: a home folder, a folder's parent, the whole disk
AWAY = re.compile(
    r"\$\{?(?:env:)?(?:home|userprofile|oldpwd)\b|expanduser|path\.home|\bdirname\b[^\n]*\b(?:pwd|dirname)\b|os\.pardir"
    r"|\.parent\.parent\b|\.parents\[|\bcd\s*(?:-|~)?\s*(?:$|[;&|\n])"
    r"|\b(?:ls|find|cd|grep|rg|du|tree|cat)\b[^|;&\n'\"]*\s[/~](?=\s|\*|$)"
)


# How a real absolute path starts, also in Git Bash. A line break in a script, \\n, isn't one.
TOPS = {x.name.lower() for x in Path("/").iterdir()} | set("cdefgh")


def real(place):
    return place[0] != "/" or ".." in place or place.split("/")[1] in TOPS


def outside(steps, folder, own_scratch=None):
    """Every tool call that could go online, or names a place outside the agent's own folder. The
    scratch folder counts as its own if it was empty when the agent started. This reads commands and the
    scripts an agent writes. It's a check, not a wall: a place put together piece by piece gets by."""
    mine = [str(folder), str(HERE), shown(folder), "/dev/null"]
    mine += [own_scratch, shown(own_scratch)] if own_scratch else []
    mine += re.findall(r"\S*/\S*", os.environ.get("AGENT_PYTHON", ""))
    mine = [x.replace("\\", "/").lower() for x in mine]
    mine += [re.sub(r"^(?:/mnt)?/([a-z])/|^([a-z]):/", r"/\1\2/", x) for x in mine]  # in Git Bash
    # and what Claude Code saved of one background command, by its exact name
    mine = [*map(re.escape, mine), r"\S*/tasks/\w+\.output"]
    allowed, found = re.compile(rf"(?:{'|'.join(mine)})(?:/|$)"), []
    for _, _, calls in steps:
        for name, given in calls:
            written = ""
            values = given.values() if isinstance(given, dict) else [given]
            if name in ("Write", "Edit"):  # what it writes isn't a place, where it writes is
                script = str(given.get("file_path", "")).endswith((".py", ".sh", ".ps1"))
                written = str(given.get("content", "") or given.get("new_string", ""))
                written = re.sub(r"^#!.*", "", written).lower() if script else ""
                values = [given.get("file_path", "")]
            text = " ".join(map(str, values)).replace("\\", "/").lower()
            places = [x for x in PLACE.findall(text) if ".." in x or not allowed.match(x)]
            places = [x for x in places if real(x)]
            code = text if name in ("Bash", "PowerShell", "Monitor") else written
            ways = [m[0].strip() for x in (ONLINE, AWAY) for m in x.finditer(code)]
            ways += [
                x for x in PLACE.findall(written) if real(x) and (".." in x or not allowed.match(x))
            ]
            if places or ways or name not in LOCAL:
                found.append(f"{name}: {' '.join(places + ways) or text[:200]}")
    return found


# ---- the command line


def advance(run, max_tokens=0):
    """The folder an agent should work on next, or None and why the run is over."""
    waiting = [f for f in folders(run) if not (f / "round.json").exists()]
    for folder in waiting:
        if (folder / "job.json").exists():
            return folder, None
        shutil.rmtree(folder)  # it was interrupted while the folder was being made
    if stop := why_stop(run, max_tokens):
        return None, stop
    return next_round(run), None


def hand_over(folder, again):
    begin(folder)
    print("\n1. Start one new subagent with exactly this prompt, and nothing else:\n")
    print(f"   Read {shown(folder / 'prompt.md')} and do what it says.")
    print(
        "\n2. When it has stopped, note the tokens your harness reports for it (-1 if unknown):\n"
    )
    print(f"   python loop/loop.py used {folder} <tokens> --transcript <its log, if there is one>")
    print(f"\n3. {again}")


def run_agent(folder, agent):
    """Start an agent by command, with its prompt at the end, and wait for it."""
    begin(folder)
    prompt = (folder / "prompt.md").read_text(encoding="utf-8")
    log = folder / "agent.jsonl"
    with open(log, "w", encoding="utf-8") as output:
        subprocess.run([*shlex.split(agent), prompt], cwd=folder, stdout=output, check=False)
    try:
        total = spent(read_transcript(log))
        close(folder, total["new"] + total["written"], log)
    except SystemExit:  # this agent doesn't write a log we can read
        close(folder, -1)


def source(project, chip):
    """The best kernel a project has for a chip, or the starting one if that's all there is."""
    task = load_task(project, chip)
    return ROOT / project / task.get("best", task["start"])


def materials(args):
    """What --give means: lessons and kernels from the knowledge base and from earlier runs."""
    lessons, kernels = [], []
    if args.command == "port":
        for chip in (args.source, args.chip):
            if missing := setup.unfinished(args.project, chip):
                raise SystemExit("\n".join(missing))
        kernel = args.kernel or source(args.project, args.source)
        wanted = load_task(args.project, args.source)["suffix"]
        if not kernel.exists() or kernel.suffix != wanted:
            raise SystemExit(f"{kernel} isn't a {wanted} file.")
        # what was learned about this kernel there, and about the new chip with other kernels
        known = knowledge.choose(knowledge.load(), args.project, args.chip)
        lessons = [x for x in known if args.source in (x["learned_on"], *knowledge.chips(x))]
        lessons += [x for x in known if x["learned_on"] == args.chip and x not in lessons]
        print(f"The agents get {kernel.name} from {args.source} and {len(lessons)} lessons.")
        if not lessons:
            print("The knowledge base has none that fit yet, so only the kernel moves.")
        return lessons, [(args.source, kernel)]
    if args.give in ("lessons", "both"):
        lessons = knowledge.choose(knowledge.load(), args.project, args.chip)
    if args.give in ("kernel", "both"):
        tasks = (ROOT / args.project / "task.toml").read_text(encoding="utf-8")
        for other in re.findall(r"^\[([\w-]+)\]", tasks, re.M):
            if other not in (args.chip, "all") and (
                b := load_task(args.project, other).get("best")
            ):
                kernels.append((other, ROOT / args.project / b))
    return lessons, kernels


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    c = commands.add_parser("setup", help="what works on this computer, and what is missing")
    c.add_argument("project", nargs="?")
    c.add_argument("chip", nargs="?")
    c = commands.add_parser("run", help="start a run, or carry on with it")
    p = commands.add_parser("port", help="take a kernel and its lessons to another chip")
    c.add_argument("project", help="a folder with a task.toml")
    c.add_argument("chip", help="a section of chips.toml")
    c.add_argument("--give", choices=GIVE, default="lessons", help="what agents get to start with")
    p.add_argument("project", help="a folder with a task.toml")
    p.add_argument("--from", dest="source", required=True, help="the chip it's fast on")
    p.add_argument("--to", dest="chip", required=True, help="the new chip")
    p.add_argument("--kernel", type=Path, help="another kernel than the project's best one")
    for c in (c, p):
        c.add_argument("--name", required=True, help="the run's folder")
        c.add_argument("--rounds", type=int, default=3)
        c.add_argument("--tries", type=int, help="per round, 4 if not given")
        c.add_argument("--looks", type=int, help="quick timings per round that aren't tries, 8")
        c.add_argument(
            "--minutes", type=int, default=0, help="limit for tests and timings of all rounds"
        )
        c.add_argument(
            "--asks", type=int, help="questions about the math per round, 4 if they can be answered"
        )
        c.add_argument("--long", action="store_true", help="many tries per agent, and a journal")
        c.add_argument(
            "--max-tokens",
            type=int,
            default=0,
            help="new tokens. They are counted from each round's log if `used` got one",
        )
        c.add_argument("--agent", help="a command that starts agents, instead of your coding agent")
    c = commands.add_parser("status", help="how far a run is, and if it's stuck")
    c.add_argument("run", type=Path, help="the run's folder")
    c.add_argument("--transcript", type=Path, help="its agent's log, to see the tokens so far")
    for name in ("try", "finish", "look"):
        c = commands.add_parser(name)
        c.add_argument("folder", type=Path)
        if name == "look":
            c.add_argument("--case", help="one of the project's sizes")
            c.add_argument("--sweep", help='values for one number of the kernel, like "M=4,6,8"')
    c = commands.add_parser("ask", help="a question about the math of an idea")
    c.add_argument("folder", type=Path)
    c.add_argument("question", help="a file in that folder")
    c = commands.add_parser("used", help="close a round: what its agent used")
    c.add_argument("folder", type=Path)
    c.add_argument("tokens", type=int)
    c.add_argument("--transcript", type=Path)
    args = parser.parse_args()

    if args.command == "try":
        return print(attempt(args.folder.resolve()))
    if args.command == "look":
        return print(look(args.folder.resolve(), args.case, args.sweep))
    if args.command == "ask":
        return print(question(args.folder.resolve(), args.question))
    if args.command == "setup":
        return not setup.setup(args.project, args.chip)
    if args.command == "status":
        return print(status(args.run.resolve(), args.transcript))
    if args.command == "finish":
        return print(finish(args.folder.resolve()))
    if args.command == "used":
        return close(args.folder.resolve(), args.tokens, args.transcript)
    run = WORK / args.name
    if not run.exists():
        lessons, kernels = materials(args)
        usual = LONG if args.long else dict(tries=4, looks=8)
        tries = usual["tries"] if args.tries is None else args.tries
        looks = usual["looks"] if args.looks is None else args.looks
        asks = (ask.ASKS if ask.tools() else 0) if args.asks is None else args.asks
        more = dict(looks=looks, journal=args.long, asks=asks, minutes=args.minutes)
        create(run, args.project, args.chip, args.rounds, tries, PATIENCE, lessons, kernels, **more)
    while True:
        folder, stop = advance(run, args.max_tokens)
        if stop:
            break
        if not args.agent:
            return hand_over(folder, "Run this same command again.")
        run_agent(folder, args.agent)
    speed, kernel = best(run)
    print(f"Stopped: {stop}. The best kernel is {speed:.2f}x the start: {kernel}")
    print(hidden_words(run))
    print(f"To keep its lessons: python loop/knowledge.py merge {run}")


if __name__ == "__main__":
    sys.exit(main())
