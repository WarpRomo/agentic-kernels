"""What helps an agent on a new chip: another chip's lessons, its finished kernel, both or neither?

    python loop/experiment.py run experiments/log-linear-cpu.toml

It prints what to do next, again and again. At the end, `race` with the same file times all best
kernels together, and `report` writes results.json, a chart and tables.

First, agents work on the source chips with nothing. Their best kernels and lessons are what the
arms on the target chip get. Or the file names a kernel and lessons that are already there, for
each source under [given.<chip>]; then every repeat gets the same ones. Every run has a meaningless name and the order is random, so neither
the agents nor whoever starts them can tell the arms apart from the names.
"""

import argparse
import itertools
import math
import os
import random
import shutil
import tomllib
from pathlib import Path
from statistics import median

import knowledge
from attempt import (
    ROOT,
    WORK,
    alone,
    counted,
    load_task,
    now,
    read,
    read_log,
    speedup,
    time_kernels,
    write,
)

import loop


def make_plan(about):
    """Every run, in order. Within a repeat the sources come first, then the arms at random, or as
    the file lists them with turns = true."""
    order = random.Random(about["seed"])
    names = order.sample(range(0x1000, 0x10000), 1000)
    plan = []
    for repeat in range(1, about["repeats"] + 1):
        given = about.get("given", {})
        first = [dict(chip=c, arm="nothing") for c in about["sources"] if c not in given]
        rest = [dict(chip=c, arm=a) for c in about["targets"] for a in about["arms"]]
        order.shuffle(first)
        if not about.get("turns"):
            order.shuffle(rest)
        rest = [x for x in rest if x not in first]  # a source's own run is also its "nothing" arm
        plan += [x | dict(repeat=repeat) for x in first + rest]
    return [dict(name=f"{names.pop():x}", **x) for x in plan]


class Experiment:
    def __init__(self, path):
        self.about = tomllib.loads(path.read_text(encoding="utf-8"))
        self.name, self.folder = path.stem, WORK / path.stem
        self.project = self.about["project"]
        saved = self.folder / "plan.json"
        if not saved.exists():
            self.folder.mkdir(parents=True, exist_ok=True)
            write(saved, dict(about=self.about, runs=make_plan(self.about), redone=[]))
        self.plan = read(saved)
        if self.plan["about"] != self.about:
            raise SystemExit(f"{path} changed since this experiment began. Use another file name.")

    def run_of(self, x):
        return self.folder / x["name"]

    def materials(self, x):
        """What this run's arm gets: lessons, and kernels as (chip, file)."""
        if x["arm"] == "nothing":
            return [], []
        base, kernels = [], []
        for source in self.plan["runs"]:
            if (source["arm"], source["repeat"]) != ("nothing", x["repeat"]):
                continue
            if source["chip"] == x["chip"] or source["chip"] not in self.about["sources"]:
                continue
            knowledge.merge(base, self.run_of(source))
            speed, kernel = loop.best(self.run_of(source))
            if speed > 1:
                kernels.append((source["chip"], kernel))
        for chip, files in self.about.get("given", {}).items():
            base += knowledge.load(ROOT / files["lessons"])
            kernels.append((chip, ROOT / files["kernel"]))
        others = [c for c in self.about["sources"] if c != x["chip"]]
        lessons = knowledge.choose(base, self.project, x["chip"], others)
        for lesson in lessons:  # a source run's name means nothing to an agent
            lesson["verdicts"] = [v for v in lesson["verdicts"] if v["chip"] != x["chip"]]
        gets = dict(kernel=([], kernels), lessons=(lessons, []), both=(lessons, kernels))
        return gets[x["arm"]]

    def step(self, agent=None):
        """Move on by one round. Returns False when every run is over."""
        if "AGENT_KERNELS_SCRATCH" not in os.environ:
            raise SystemExit(
                "Agents of different arms must not see each other's files. If your harness gives "
                "all its agents one scratch folder, put it in AGENT_KERNELS_SCRATCH, and it's emptied "
                "between rounds. Otherwise set that to none."
            )
        for number, x in enumerate(self.plan["runs"], 1):
            run = self.run_of(x)
            self.stop_if_it_looked_outside(x["name"], run)
            if not run.exists():
                a = self.about
                sizes = a["rounds"], a["tries"], 0  # 0: never stop early, budgets stay equal
                more = dict(looks=a.get("looks", 0), journal=a.get("journal", False))
                more |= dict(asks=a.get("asks", 0))  # the same for every arm
                loop.create(run, self.project, x["chip"], *sizes, *self.materials(x), **more)
            folder, _ = loop.advance(run)
            if folder:
                print(f"\nRun {number} of {len(self.plan['runs'])}, {folder.name}.")
                if agent:
                    loop.run_agent(folder, agent)
                else:
                    loop.hand_over(folder, "Run this same command again.")
                return True
        print("Every run is over. Next: python loop/experiment.py race")
        return False

    def stop_if_it_looked_outside(self, name, run):
        """Someone has to look at it: the run may have seen another arm's files."""
        for folder in loop.folders(run):
            if not (folder / "round.json").exists() or (folder / "accepted.json").exists():
                continue
            if found := read(folder / "round.json").get("outside"):
                raise SystemExit(
                    f"{name}, {folder.name}: the agent left its folder or could have gone online.\n"
                    + "\n".join(found)
                    + "\nLook at its log. If it saw anything it shouldn't have, use redo. If it was "
                    + "harmless, use accept. Both need --name and --why, and are in the report."
                )

    def accept(self, name, why):
        for folder in loop.folders(self.folder / name):
            if (folder / "round.json").exists() and read(folder / "round.json").get("outside"):
                write(folder / "accepted.json", dict(why=why, time=now()))

    def redo(self, name, why):
        """Set a spoiled run aside and do it again. It stays in the report."""
        x = next(x for x in self.plan["runs"] if x["name"] == name)
        used = [
            y for y in self.plan["runs"] if y["repeat"] == x["repeat"] and y["arm"] != "nothing"
        ]
        if x["arm"] == "nothing" and x["chip"] in self.about["sources"]:
            if any(self.run_of(y).exists() for y in used):
                raise SystemExit("Other runs were already given this one's kernel or lessons.")
        old = f"{name}-set-aside-{len(self.plan['redone']) + 1}"
        self.run_of(x).rename(self.folder / old)
        self.plan["redone"].append(x | dict(name=old, again=name, why=why, time=now()))
        write(self.folder / "plan.json", self.plan)

    # ---- the final race

    def race(self):
        """All best kernels of a chip together, in fresh starts, on practice sizes and new ones. An
        exact copy of each one races too, to show how far off the race itself is."""
        found = {}
        for chip in sorted({x["chip"] for x in self.plan["runs"]}):
            task, project = load_task(self.project, chip), ROOT / self.project
            start, wrong = project / task["start"], []
            kernels, cases = {}, task["cases"] + task["new_cases"]
            for x in self.plan["runs"]:
                if x["chip"] == chip:
                    kernels[x["name"]] = loop.best(self.run_of(x))[1]
            for name, kernel in list(kernels.items()):
                with alone():  # a kernel can pass the tests and still be wrong at a new size
                    times, said = time_kernels(task, project, [kernel], cases, 1)
                if times is None:
                    print(f"{chip}, {name} fails in the final race:\n{said}")
                    wrong.append(dict(name=name, problem=said[-1500:]))
                    del kernels[name]
            copies = {n: self.copy_for_race(chip, n, k, start) for n, k in kernels.items()}
            files = list(dict.fromkeys([start, *kernels.values(), *copies.values()]))
            starts, off = [], []
            for number in range(self.about["starts"]):
                with alone():
                    times, said = time_kernels(task, project, files, cases, task["rounds"])
                if times is None:
                    raise SystemExit(f"The race failed on {chip}:\n{said}")
                starts.append(
                    {n: speedup(times, str(k), str(start))[1] for n, k in kernels.items()}
                )
                off.append(
                    {n: speedup(times, str(copies[n]), str(k))[0] for n, k in kernels.items()}
                )
                print(f"{chip}: start {number + 1} of {self.about['starts']} done", flush=True)
            found[chip] = dict(starts=starts, copies=off, wrong=wrong, time=now())
            found[chip] |= dict(new_cases=task["new_cases"])
            write(self.folder / "race.json", found)

    def copy_for_race(self, chip, name, kernel, start):
        folder = self.folder / "race-copies" / chip / name
        folder.mkdir(parents=True, exist_ok=True)
        for file in [kernel, *start.parent.glob("*.h")]:
            shutil.copy(file, folder)
        return folder / kernel.name

    # ---- the report

    def results(self):
        race = read(self.folder / "race.json")
        everyone = []
        for x in self.plan["runs"]:
            run, chip = self.run_of(x), race[x["chip"]]
            log, rounds = counted(read_log(run)), loop.rounds_done(run)
            cases = {}
            if all(x["name"] in s for s in chip["starts"]):
                cases = {
                    c: median(s[x["name"]][c] for s in chip["starts"])
                    for c in chip["starts"][0][x["name"]]
                }
            old = {c: v for c, v in cases.items() if c not in chip["new_cases"]}
            new = {c: v for c, v in cases.items() if c in chip["new_cases"]}
            best, after = 1.0, []
            for a in log:
                best = a["speed"] if a["kept"] else best
                after.append(round(best, 3))
            everyone.append(
                x
                | dict(speed=mean(cases), practice=mean(old), new=mean(new), cases=cases)
                | dict(each_start=[mean(s[x["name"]]) for s in chip["starts"] if x["name"] in s])
                | dict(after_each_try=after, wrong=sum(a["kind"] == "wrong" for a in log))
                | dict(compile_errors=len(read_log(run)) - len(log))
                | dict(extra_letters=read(run / "run.json")["extra_letters"])
                | dict(tokens=total(r["tokens"] for r in rounds))
                | dict(outside=[o for r in rounds for o in r.get("outside", [])])
                | dict(accepted=[read(f)["why"] for f in sorted(run.glob("round-*/accepted.json"))])
                | dict(hidden=[h for r in rounds for h in r.get("hidden", [])])
            )
        for x in everyone:
            same = [y for y in everyone if y["chip"] == x["chip"]]
            goal = math.sqrt(max(max(y["after_each_try"], default=1) for y in same))
            x["halfway"] = dict(speed=round(goal, 3), **self.reached(x, goal))
        return everyone

    def reached(self, x, goal):
        """How many tries and tokens a run needed to get to a speed. None if it never did."""
        run, before = self.run_of(x), 0
        rounds = {r["round"]: r for r in loop.rounds_done(run)}
        for number, a in enumerate(counted(read_log(run)), 1):
            if (a["speed"] or 0) >= goal:
                before = [r for n, r in rounds.items() if n < a["round"]]
                logs = [r.get("transcript") for r in [*before, rounds[a["round"]]]]
                if not all(logs):
                    return dict(tries=number, tokens=None)
                parts = [t["total"] for t in logs[:-1]] + [logs[-1]["per_try"][str(a["number"])]]
                return dict(tries=number, tokens=sum(p["new"] + p["written"] for p in parts))
        return dict(tries=None, tokens=None)

    def lessons(self):
        """What became of every lesson that a target run was given."""
        found = {}
        for x in self.plan["runs"]:
            run = self.run_of(x)
            given = {y["id"] for y in knowledge.load(run / "given.json")}
            for y in knowledge.load(run / "lessons.json"):
                if y["id"] not in given:
                    continue
                entry = found.setdefault((x["repeat"], y["id"]), dict(lesson=y["lesson"], runs=[]))
                used = [e for e in y["evidence"] if e["run"] == run.name]
                said = [v for v in y["verdicts"] if v["run"] == run.name]
                entry["learned"] = knowledge.measured(
                    y | dict(evidence=[e for e in y["evidence"] if e["run"] != run.name])
                )
                entry["runs"].append(
                    dict(name=x["name"], chip=x["chip"], arm=x["arm"])
                    | dict(effects=[e["effect"] for e in used], gains=[e["gain"] for e in used])
                    | dict(verdict=said[0]["verdict"] if said else "not tried")
                )
        return [dict(repeat=r, id=i, **v) for (r, i), v in found.items()]

    def report(self, output):
        found = dict(about=self.about, runs=self.results(), lessons=self.lessons())
        found |= dict(redone=self.plan["redone"], race=read(self.folder / "race.json"), made=now())
        output.mkdir(parents=True, exist_ok=True)
        write(output / "results.json", found)
        page = f"# {self.name}\n\n"
        for chip in self.about["targets"]:
            runs = [x for x in found["runs"] if x["chip"] == chip]
            (output / f"{chip}.svg").write_text(chart(runs, self.about["arms"]), encoding="utf-8")
            page += f"## {chip}\n\n![Every run on {chip}]({chip}.svg)\n\n"
            page += table(runs, self.about["arms"]) + "\n" + compare(runs, self.about) + "\n"
            off = [v for s in found["race"][chip]["copies"] for v in s.values()]
            if off:
                page += (
                    f"Exact copies of these kernels, in the same race, came out {min(off):.3f}x to "
                )
                page += (
                    f"{max(off):.3f}x as fast. A difference inside that range means nothing.\n\n"
                )
        sources = [x for x in found["runs"] if x["chip"] not in self.about["targets"]]
        if sources:
            page += "## Where the kernels and lessons came from\n\n" + table(sources, ["nothing"])
        page += "\nExtra to read is about how many tokens of lessons and kernels an agent was "
        page += "given, at 4 letters per token.\n"
        for x in found["runs"]:
            for h in x["hidden"]:
                if h["result"] != "passed":
                    page += (
                        f"\n**{x['name']} ({x['arm']}): {h['kernel']} fails the hidden checks.**\n"
                    )
        page += "\n## What became of the lessons\n\n" + lesson_table(found["lessons"])
        for x in found["runs"]:
            for why in x["accepted"]:
                page += f"\n{x['name']} ({x['arm']}): an agent left its folder. Harmless: {why}\n"
        for x in found["redone"]:
            page += f"\nRun {x['again']} ({x['arm']}) was done again. {x['why']}\n"
        (output / "README.md").write_text(page, encoding="utf-8", newline="\n")
        for x in self.plan["runs"]:  # every try's code and result, without the agents' folders
            to = output / "runs" / x["name"]
            to.mkdir(parents=True, exist_ok=True)
            for name in ("attempts.jsonl", "lessons.json", "given.json"):
                shutil.copy(self.run_of(x) / name, to)
            shutil.copytree(self.run_of(x) / "attempts", to / "attempts", dirs_exist_ok=True)
        print(f"Written to {output}")


def mean(cases):
    """The geometric mean, or None if there is nothing."""
    return math.exp(sum(map(math.log, cases.values())) / len(cases)) if cases else None


def total(values):
    values = list(values)
    return None if None in values else sum(values)


def cell(value, form="{}"):
    return "-" if value is None else form.format(value)


def in_order(runs, arms):
    return sorted(runs, key=lambda x: (arms.index(x["arm"]), x["repeat"]))


def table(runs, arms):
    text = "| Given | Repeat | Speedup | Lowest and highest start | Practice sizes | New sizes | "
    text += "Tries to halfway | Wrong | Doesn't compile | Extra to read | Tokens |\n"
    text += "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"
    for x in in_order(runs, arms):
        text += f"| {x['arm']} | {x['repeat']} | **{cell(x['speed'], '{:.2f}x')}** | "
        ends = x["each_start"]
        text += f"{min(ends):.2f}x to {max(ends):.2f}x | " if ends else "- | "
        text += f"{cell(x['practice'], '{:.2f}x')} | {cell(x['new'], '{:.2f}x')} | "
        text += f"{cell(x['halfway']['tries'])} | {x['wrong']} | {x['compile_errors']} | "
        text += f"{x['extra_letters'] // 4:,} | "
        text += f"{cell(x['tokens'], '{:,}')} |\n"
    return text


def chance(ours, theirs):
    """How often a random split of the same runs gives averages at least this far apart (on a log
    scale). An exact permutation test, two-sided."""
    logs = [math.log(x) for x in [*ours, *theirs]]
    everything, n = sum(logs), len(ours)

    def gap(part):
        return abs(sum(part) / n - (everything - sum(part)) / (len(logs) - n))

    seen = gap(logs[:n]) - 1e-9
    splits = [gap(part) >= seen for part in itertools.combinations(logs, n)]
    return sum(splits) / len(splits)


def compare(runs, about):
    """The comparisons chosen before the experiment, then the others, which are only exploratory."""
    if about["repeats"] < 3:
        return (
            "This few runs show what a run costs and if the setup works. They can't show which arm "
            "is better.\n"
        )
    by_arm = {a: {x["repeat"]: x["speed"] for x in runs if x["arm"] == a} for a in about["arms"]}
    main = [tuple(x) for x in about["main"]]
    others = [x for x in itertools.combinations(about["arms"], 2)]
    others = [x for x in others if x not in main and x[::-1] not in main]
    limit = 0.05 / len(main)
    text = f"A main comparison counts as a real difference below {limit:g}, which is 0.05 shared "
    text += f"by {len(main)}. The ratio compares geometric means. "
    text += "Every repeat got the same kernel and lessons" if about.get("given") else ""
    text += ".\n\n" if about.get("given") else "Each repeat has its own source run.\n\n"
    text += "| | Ratio | Chance of a gap this big by luck | Ratio for each source | |\n"
    text += "|---|---:|---:|---|---|\n"
    for one, two in main + others:
        ours, theirs = ([x for x in by_arm[a].values() if x] for a in (one, two))
        if not ours or not theirs:
            continue
        ratio = mean(dict(enumerate(ours))) / mean(dict(enumerate(theirs)))
        luck = chance(ours, theirs)
        pairs = [
            f"{by_arm[one][r] / by_arm[two][r]:.2f}x"
            for r in sorted(by_arm[one])
            if by_arm[one][r] and by_arm[two].get(r)
        ]
        verdict = "exploratory"
        if (one, two) in main:
            verdict = "**real difference**" if luck < limit else "not shown"
        text += f"| {one} vs {two} | {ratio:.2f}x | {luck:.3f} | {', '.join(pairs)} | {verdict} |\n"
    failed = [x for x in runs if not x["speed"]]
    if failed:
        text += (
            f"\n{len(failed)} runs gave wrong answers in the final race and aren't in this table.\n"
        )
    return text


def lesson_table(lessons):
    text = "| Lesson | Measured where it was learned | On the new chip |\n|---|---|---|\n"
    for x in lessons:
        runs = []
        for r in x["runs"]:
            tries = ", ".join(
                e + (f" ({g:.2f}x)" if g else "") for e, g in zip(r["effects"], r["gains"])
            )
            runs.append(f"{r['chip']}, {r['arm']}: {tries or 'not used'}; agent: {r['verdict']}")
        words = x["lesson"].replace("|", "/")
        text += f"| {words} | {x['learned']} | {'<br>'.join(runs)} |\n"
    return text


def chart(runs, arms):
    """One dot per run on a log scale, one row per arm."""
    left, right, top, row = 110, 40, 50, 46
    width, height = 720, top + row * len(arms) + 44
    speeds = [x["speed"] for x in runs if x["speed"]] or [1]
    high = max(speeds) * 1.25

    def x_of(speed):
        return left + math.log(speed) / math.log(max(high, 1.1)) * (width - left - right)

    def text(x, y, words, color="#666666", anchor="middle", size=12, weight=400):
        return (
            f'<text x="{x:.1f}" y="{y:.1f}" fill="{color}" text-anchor="{anchor}" '
            f'font-size="{size}" font-weight="{weight}">{words}</text>'
        )

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        'font-family="system-ui, -apple-system, Segoe UI, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        text(16, 26, "Speedup over the plain kernel, one dot per run", "#191919", "start", 16, 600),
    ]
    floor = top + row * len(arms)
    for mark in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000):
        if mark <= high:
            x = x_of(mark)
            svg.append(f'<path d="M{x:.1f} {top}V{floor}" stroke="#e7e7e7"/>')
            svg.append(text(x, floor + 18, f"{mark}x"))
    svg.append(text((left + width - right) / 2, floor + 36, "log scale"))
    for i, arm in enumerate(arms):
        y = top + row * (i + 0.5)
        svg.append(text(left - 14, y + 4, arm, "#191919", "end", 13))
        found = sorted(x["speed"] for x in runs if x["arm"] == arm and x["speed"])
        if len(found) > 1:
            ends = f"M{x_of(found[0]):.1f} {y}H{x_of(found[-1]):.1f}"
            svg.append(f'<path d="{ends}" stroke="#257de0" stroke-width="2" opacity="0.4"/>')
        for speed in found:
            svg.append(
                f'<circle cx="{x_of(speed):.1f}" cy="{y}" r="6" fill="#257de0" stroke="#ffffff" '
                f'stroke-width="2"><title>{arm}: {speed:.2f}x</title></circle>'
            )
        if found:
            svg.append(text(x_of(found[-1]), y - 11, f"{found[-1]:.1f}x"))
    return "\n".join([*svg, "</svg>\n"])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=("run", "race", "report", "redo", "accept"))
    parser.add_argument("experiment", type=Path, help="a file from experiments/")
    parser.add_argument("--agent", help="a command that starts an agent, instead of your own")
    parser.add_argument("--name", help="redo, accept: which run")
    parser.add_argument("--why", help="redo: what spoiled it. accept: why it's harmless")
    args = parser.parse_args()
    experiment = Experiment(args.experiment)
    if args.command == "run":
        while experiment.step(args.agent) and args.agent:
            pass
    elif args.command == "race":
        experiment.race()
    elif args.command == "report":
        experiment.report(args.experiment.with_suffix(""))
    elif args.name and args.why:
        getattr(experiment, args.command)(args.name, args.why)
    else:
        parser.error(f"{args.command} needs --name and --why")


if __name__ == "__main__":
    main()
