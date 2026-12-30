"""The knowledge base: short lessons, each with what was measured, chip by chip.

    python loop/knowledge.py show [kernel] [--chip cpu]
    python loop/knowledge.py merge <a run's folder>

Agents write the words and the loop writes the numbers. A lesson says what to do, why it works, how
to do it and when it should hold. Its evidence is a list of measured tries. When an agent uses a
lesson on another chip, that try is added, so a lesson shows where it carried over and where not.
"""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "knowledge.json"
LIMITS = {"lesson": 250, "why": 300, "how": 700, "holds_when": 300}  # letters
MOST = 4  # lessons per round
SHOWN = 24  # lessons an agent gets at most
VERDICTS = ("carried over", "did not carry over", "misled", "not tried")
NOTICEABLE = 1.03  # smaller changes count as no effect


def load(path=BASE):
    return json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).exists() else []


def save(lessons, path=BASE):
    text = json.dumps(lessons, indent=1, ensure_ascii=False) + "\n"
    half = Path(path).with_suffix(".half")
    half.write_text(text, encoding="utf-8", newline="\n")
    half.replace(path)


def effect(attempt):
    """What one try did to the best speed so far: helped, no effect, hurt or wrong answers."""
    if attempt["gain"] is None:
        return "wrong answers" if attempt["kind"] == "wrong" else "failed"
    if attempt["gain"] >= NOTICEABLE:
        return "helped"
    return "hurt" if attempt["gain"] <= 1 / NOTICEABLE else "no effect"


def problems(written, tries, given):
    """What is wrong with an agent's lessons.json, in words it can act on. Empty if it's fine."""
    if not isinstance(written, dict) or set(written) != {"new", "given"}:
        return ['lessons.json needs exactly two lists, "new" and "given"']
    found = []
    if len(written["new"]) > MOST:
        found.append(f"at most {MOST} new lessons, this has {len(written['new'])}")
    for i, lesson in enumerate(written["new"], 1):
        if set(lesson) != {"kind", *LIMITS, "tries"}:
            found.append(f"lesson {i} needs kind, {', '.join(LIMITS)} and tries, nothing else")
            continue
        if lesson["kind"] not in ("do", "avoid"):
            found.append(f'lesson {i}: kind is "do" or "avoid"')
        for name, most in LIMITS.items():
            if not 0 < len(lesson[name]) <= most:
                found.append(f"lesson {i}: {name} has {len(lesson[name])} letters, at most {most}")
        if "```" in json.dumps(lesson):
            found.append(f"lesson {i}: words only, no code blocks")
        if not lesson["tries"] or not set(lesson["tries"]) <= set(tries):
            found.append(f"lesson {i}: tries must list the numbers of your own tries, {tries}")
    verdicts = {x.get("id"): x.get("verdict") for x in written["given"]}
    if missing := [x for x in given if x not in verdicts]:
        found.append(f"given: say what became of {', '.join(missing)}")
    if set(verdicts.values()) - set(VERDICTS):
        found.append(f"given: a verdict is one of {', '.join(VERDICTS)}")
    return found


def evidence(attempt, chip, run):
    return dict(
        chip=chip, run=run, number=attempt["number"], gain=attempt["gain"], effect=effect(attempt)
    )


def add(lessons, written, attempts, project, chip, run):
    """Take in what one round learned. Changes `lessons`, and returns the ids of the new ones."""
    numbered, new = {a["number"]: a for a in attempts}, []
    for lesson in written["new"]:
        start = f"{project}/{chip}/"
        taken = [int(x["id"].rsplit("/", 1)[1]) for x in lessons if x["id"].startswith(start)]
        words = {k: lesson[k] for k in ("kind", *LIMITS)}
        entry = dict(id=f"{start}{max(taken, default=0) + 1}", kernel=project, learned_on=chip)
        entry |= words | dict(evidence=[evidence(numbered[n], chip, run) for n in lesson["tries"]])
        lessons.append(entry | dict(verdicts=[]))
        new.append(entry["id"])
    note(lessons, written["given"], attempts, chip, run)
    return new


def note(lessons, verdicts, attempts, chip, run):
    """Add how earlier lessons did: the measured tries that used them, and the agent's verdict."""
    by_id = {x["id"]: x for x in lessons}
    for a in attempts:
        for name in a["lessons"]:
            entry = evidence(a, chip, run)
            if name in by_id and entry not in by_id[name]["evidence"]:
                by_id[name]["evidence"].append(entry)
    for x in verdicts:
        if x["id"] in by_id and x["verdict"] != "not tried":
            said = dict(chip=chip, run=run, verdict=x["verdict"], note=x.get("note", "")[:200])
            by_id[x["id"]]["verdicts"].append(said)


def choose(lessons, project, chip, only_from=None):
    """What to give an agent: lessons about this kernel from any chip, and about this chip from any
    kernel. only_from limits it to lessons learned on those chips. Best measured gain first."""
    if only_from is not None:
        found = [x for x in lessons if x["kernel"] == project and x["learned_on"] in only_from]
    else:
        found = [x for x in lessons if x["kernel"] == project or x["learned_on"] == chip]

    def strength(x):
        return max((abs((e["gain"] or 1) - 1) for e in x["evidence"]), default=0)

    return sorted(found, key=lambda x: -strength(x))[:SHOWN]


def measured(lesson):
    """One phrase per chip, like "intel: helped (1.37x), no effect (1.00x)"."""
    chips = {}
    for e in lesson["evidence"]:
        size = f" ({e['gain']:.2f}x)" if e["gain"] else ""
        chips.setdefault(e["chip"], []).append(e["effect"] + size)
    return "; ".join(f"{chip}: {', '.join(found)}" for chip, found in chips.items())


def write(lessons):
    """The lessons as an agent or a person reads them."""
    text = ""
    for x in lessons:
        text += f"**{x['id']}** ({x['kind']}): {x['lesson']}\n"
        text += f"- Why: {x['why']}\n- How: {x['how']}\n- Should hold when: {x['holds_when']}\n"
        text += f"- Measured: {measured(x)}\n"
        for v in x["verdicts"]:
            text += f"- On {v['chip']} it {v['verdict']}. {v['note']}".rstrip() + "\n"
        text += "\n"
    return text


def merge(base, run):
    """Add a finished run's lessons and evidence to the knowledge base. Running it twice is safe.
    A file do-not-merge.txt in the run says why its lessons can't be trusted, and keeps them out."""
    if (reason := run / "do-not-merge.txt").exists():
        raise SystemExit(f"{run.name} is kept out: {reason.read_text(encoding='utf-8').strip()}")
    about = json.loads((run / "run.json").read_text(encoding="utf-8"))
    attempts = [json.loads(x) for x in (run / "attempts.jsonl").read_text().splitlines()]
    if any(e["run"] == run.name for x in base for e in x["evidence"]):
        return []
    new, names = [], {}
    for x in load(run / "lessons.json"):
        if x["evidence"][0]["run"] != run.name:
            continue  # it was given to this run, so the base has it
        old, start = x["id"], f"{about['project']}/{about['chip']}/"
        taken = [int(y["id"].rsplit("/", 1)[1]) for y in base if y["id"].startswith(start)]
        names[old] = f"{start}{max(taken, default=0) + 1}"
        base.append(x | dict(id=names[old]))
        new.append(names[old])
    given = {x["id"]: x for x in load(run / "given.json")}
    verdicts = [
        dict(id=x["id"], verdict=v["verdict"], note=v["note"])
        for x in load(run / "lessons.json")
        if x["id"] in given
        for v in x["verdicts"]
        if v["run"] == run.name
    ]
    outside = [a | dict(lessons=[n for n in a["lessons"] if n in given]) for a in attempts]
    note(base, verdicts, outside, about["chip"], run.name)
    return new


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    show = commands.add_parser("show")
    show.add_argument("kernel", nargs="?")
    show.add_argument("--chip", help="only lessons learned on this chip")
    commands.add_parser("merge").add_argument("run", type=Path)
    args = parser.parse_args()
    lessons = load()
    if args.command == "merge":
        new = merge(lessons, args.run.resolve())
        save(lessons)
        print(f"{len(new)} new lessons, {len(lessons)} in all.")
    else:
        found = [x for x in lessons if args.kernel in (None, x["kernel"])]
        print(write([x for x in found if args.chip in (None, x["learned_on"])]))


if __name__ == "__main__":
    main()
