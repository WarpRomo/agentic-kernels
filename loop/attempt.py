"""One try: compile a kernel, test it, and time it if it's right. Agents get results no other way.

Tests, reference and benchmark always come from the project itself, so an agent can't change them.
Every try is logged, failures included. One lock for the whole computer keeps two timings from
running at once.
"""

import contextlib
import fcntl
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
from pathlib import Path
from statistics import median

import ask
import quiet

ROOT = Path(__file__).resolve().parent.parent
WORK = Path(os.environ.get("AGENT_KERNELS_WORK", ROOT / "work"))
NEEDS_SOMEONE = 75  # a project's command ends with this when its chip must not be used for now
COMPILE_ERRORS = 3  # free compile errors per try
CLOSE = 1.10  # a gain or loss smaller than this is timed again
MORE_STARTS = 2  # how often. Times of the same code can differ by a few percent between starts
LEAST = 1.01  # a smaller gain never makes a new best, however quiet the computer is
LOOK = 70  # seconds for one quick look, if the project's `look_seconds` doesn't say more
LONGEST = 1200  # seconds for one timing. A run lowers it, once it knows how long its start takes

HELD = []  # the locks, while this program has them


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S %z")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, what):
    """All or nothing, so a crash can't leave half a file."""
    half = path.with_suffix(".half")
    half.write_text(json.dumps(what, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    half.replace(path)


def load_task(project, chip):
    """What the project says about this kernel on this chip, together with the chip itself."""
    chips = tomllib.loads((ROOT / "chips.toml").read_text(encoding="utf-8"))
    tasks = tomllib.loads((ROOT / project / "task.toml").read_text(encoding="utf-8"))
    if chip not in chips or chip not in tasks:
        raise SystemExit(f"{chip} needs a section in chips.toml and in {project}/task.toml.")
    return tasks.get("all", {}) | chips[chip] | tasks[chip]


def read_log(run):
    path = run / "attempts.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    return [json.loads(x) for x in lines]


def best_of(run, log, start):
    """(speed, file) of the best kernel so far: the last one that beat the best before it."""
    kept = [a for a in log if a["kept"]]
    return (kept[-1]["speed"], run / kept[-1]["kernel"]) if kept else (1.0, start)


def hidden_check(task, project, kernel):
    """Checks that no agent can read, on a kernel that would become the best. It can pass every test
    an agent sees and still be wrong elsewhere. This comes at once and not after the round: otherwise
    a slower kernel that is right would lose to a fast one that is wrong."""
    words = command(task, "hidden", kernel=kernel)
    passed, said = run_command(words, project, task["env"], 900)
    return dict(hidden="passed") if passed else dict(hidden="FAILED", hidden_said=said[-1500:])


def counted(attempts):
    """The ones that used up a try. Kernels that don't compile don't."""
    return [a for a in attempts if a["kind"] != "compile"]


@contextlib.contextmanager
def alone(short=False):
    """Only one test or timing at a time on this computer. AGENT_KERNELS_LOCK can point at the lock
    of another program that also times things.

    Work of more than about a minute first takes a second lock, and keeps it until it's done. So only
    one long job at a time waits for the real lock, and short work never stands behind a whole line."""
    path = Path(os.environ.get("AGENT_KERNELS_LOCK", WORK / "chip.lock"))
    path.parent.mkdir(parents=True, exist_ok=True)
    names = [path] if short else [path.with_name(path.name + ".line"), path]
    with contextlib.ExitStack() as files:
        HELD[:] = [files.enter_context(open(name, "w")) for name in names]
        try:
            for lock in HELD:
                fcntl.flock(lock, fcntl.LOCK_EX)
            yield
        finally:
            HELD.clear()


@contextlib.contextmanager
def aside():
    """Let others use the chip for a moment, then wait in line for it again."""
    for lock in reversed(HELD):
        fcntl.flock(lock, fcntl.LOCK_UN)
    try:
        yield
    finally:
        for lock in HELD:
            fcntl.flock(lock, fcntl.LOCK_EX)


def command(task, name, **values):
    values["cases"] = " ".join(shlex.quote(c) for c in values.pop("cases", []))
    return shlex.split(task[name].format(python=sys.executable, **values))


def run_command(words, folder, env, seconds=300):
    """Returns (worked, last lines of output). A kernel that hangs is stopped."""
    try:
        done = subprocess.run(
            words,
            cwd=folder,
            env=os.environ | env,
            capture_output=True,
            text=True,
            timeout=seconds,
        )
    except subprocess.TimeoutExpired:
        said = f"stopped after {seconds} seconds. It probably hangs: a loop that never ends, or "
        return False, said + "cores that wait for each other"
    output = (done.stdout + done.stderr).replace(f"{ROOT}/", "").replace(f"{sys.prefix}/", "")
    output = "\n".join(output.splitlines()[-40:])[-4000:]
    if done.returncode == NEEDS_SOMEONE:  # not the kernel's fault for sure, so it isn't logged
        raise SystemExit(f"Stopped, and this try doesn't count. The chip needs someone:\n{output}")
    return done.returncode == 0, output


def time_kernels(task, project, kernels, cases, rounds):
    """Race some kernels. Returns the milliseconds of every round, per case, or what went wrong."""
    with tempfile.TemporaryDirectory() as temporary:
        output = Path(temporary) / "result.json"
        names = " ".join(shlex.quote(str(k)) for k in dict.fromkeys(kernels))
        words = command(task, "time", kernels=names, cases=cases, output=output, rounds=rounds)
        longest = task.get("longest", LONGEST)
        run = lambda: run_command(words, project, task["env"], longest)  # noqa: E731
        worked, said = quiet.undisturbed(run, aside=aside)
        if not worked:
            return None, said
        return {r["case"]: r["milliseconds"] for r in read(output)["results"]}, None


def speedup(results, new, old):
    """How many times faster `new` is than `old`: per case, and the geometric mean of those.
    Both ran in every round, so comparing within a round cancels heat and clocks."""
    cases = {
        case: median(a / b for a, b in zip(times[old], times[new]))
        for case, times in results.items()
    }
    return math.exp(sum(map(math.log, cases.values())) / len(cases)), cases


@contextlib.contextmanager
def exact_copy(kernel, folder):
    """The same kernel under another name. What a race says about the two is the race's own error."""
    copy = folder / f"copy-of-best{kernel.suffix}"
    shutil.copy(kernel, copy)
    try:
        yield copy
    finally:
        copy.unlink()


def compare(task, project, kernel, start, best, copy):
    """Race a kernel against the starting one, the best so far and an exact copy of that best, all in
    the same rounds. A close call is raced again in fresh starts, and the median start counts.
    Returns (results, gain of each start, how far off the copy was in each, what went wrong)."""
    results, gains, errors = None, [], []
    for kernels in [[start, best, copy, kernel]] + [[best, copy, kernel]] * MORE_STARTS:
        times, said = time_kernels(task, project, kernels, task["cases"], task["rounds"])
        if times is None:
            return None, [], [], said
        results = results or times
        gains.append(speedup(times, str(kernel), str(best))[0])
        off = speedup(times, str(copy), str(best))[0]
        errors.append(max(off, 1 / off))
        close = max(CLOSE, errors[0])
        if best == kernel or not 1 / close < gains[0] < close:
            break
    return results, gains, errors, None


def needed(errors):
    """The gain that makes a new best: more than an exact copy of the old one showed."""
    return max([LEAST, *errors])


def compile_test_time(task, project, kernel, start, best=None):
    """Returns (kind, speed, speed per case, milliseconds per case, gains, the copy's errors, what
    went wrong)."""
    env = task["env"]
    worked, said = run_command(command(task, "compile", kernel=kernel), project, env)
    if not worked:
        return "compile", None, {}, {}, [], [], said
    worked, said = run_command(command(task, "check", kernel=kernel), project, env)
    if not worked and said.strip().endswith("No module named pytest"):
        raise SystemExit(f"The tests can't run here, which says nothing about the kernel: {said}")
    if not worked:
        return "wrong", None, {}, {}, [], [], said
    if best:
        with exact_copy(best, kernel.parent) as copy:
            results, gains, errors, said = compare(task, project, kernel, start, best, copy)
    else:
        results, gains, errors, said = compare(task, project, kernel, start, start, start)
    if results is None:
        return "timing", None, {}, {}, [], [], said
    speed, cases = speedup(results, str(kernel), str(start))
    times = {c: median(t[str(kernel)]) for c, t in results.items()}
    return "ok", speed, cases, times, gains, errors, None


def report(task, project, kernel, seconds=300):
    """What the compiler or a check says about a kernel, such as registers that didn't fit. Empty if
    the project has no `report` command for this chip."""
    if "report" not in task:
        return ""
    worked, said = run_command(
        command(task, "report", kernel=kernel), project, task["env"], seconds
    )
    return said.strip() if worked else ""


def why(task, project, kernel):
    """What the project finds out about a kernel with wrong answers, such as "right on the processor,
    so the compiler did it". Empty if it has no `why` command for this chip."""
    if "why" not in task:
        return ""
    worked, said = run_command(command(task, "why", kernel=kernel), project, task["env"], 600)
    return said.strip() if worked else ""


def variants(text, sweep):
    """{value: the same kernel with that value}. `sweep` is like "M=4,6,8", and the kernel has one line
    like "#define M 6", "int M = 6" or "M:6". Otherwise a sentence that says what is wrong."""
    name, _, values = sweep.rpartition("=")
    values = [x.strip() for x in values.split(",")]
    if not name or not all(x.isdigit() for x in values) or not 2 <= len(set(values)) <= 6:
        return 'Write it like --sweep "M=4,6,8", with 2 to 6 whole numbers.'
    places = list(re.finditer(rf"(?<!\w)({re.escape(name)}[ \t]*[ \t:=][ \t]*)\d+\b(?!\.)", text))
    if len(places) != 1:
        found = f"It's there {len(places)} times" if places else "It isn't there"
        return f"The kernel needs exactly one place that sets {name} to a number. {found}."
    a, b = places[0].end(1), places[0].end()
    return {x: text[:a] + x + text[b:] for x in dict.fromkeys(values)}


def look(folder, case=None, sweep=None):
    """A quick timing of one size against the best kernel so far. It isn't a try: nothing is tested
    exactly, one start decides nothing, and it can't make a new best. With `sweep`, one number of the
    kernel takes several values, all in the same race."""
    run, job = folder.parent, read(folder / "job.json")
    about = read(run / "run.json")
    task, project = load_task(about["project"], about["chip"]), ROOT / about["project"]
    case = case or task["cases"][0]
    if (folder / "round.json").exists() or (folder / "finished.json").exists():
        return "This round is over."
    if case not in task["cases"]:
        return "Choose one of these sizes: " + ", ".join(f'"{c}"' for c in task["cases"])
    made = f"kernel{task['suffix']}"
    texts = {"": (folder / made).read_text(encoding="utf-8")}
    if sweep:
        texts = variants(texts[""], sweep)
        if isinstance(texts, str):
            return texts
    log = run / "looks.jsonl"
    limit = task.get("look_seconds", LOOK)
    with alone(short=limit <= LOOK):
        if used_up := over(run, about):
            return used_up
        seen = [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
        left = about.get("looks", 0) - sum(x["round"] == job["round"] and x["counts"] for x in seen)
        if left <= 0:
            return "No looks left in this round. Tries still work."
        kernels = {}
        for value, text in texts.items():
            end = f"-{value}" if sweep else ""
            kernel = kernels[value] = run / "looks" / f"{len(seen) + 1:03}{end}{task['suffix']}"
            kernel.parent.mkdir(exist_ok=True)
            kernel.write_bytes(text.encode()) if sweep else shutil.copy(folder / made, kernel)
        start = project / task["start"]
        for header in start.parent.glob("*.h"):  # the original ones
            shutil.copy(header, kernel.parent)
        _, best = best_of(run, read_log(run), start)
        began, times, free = time.time(), None, quiet.FREE[0]

        def left_over():
            return max(5, round(limit - (time.time() - began)))

        for kernel in kernels.values():
            words = command(task, "compile", kernel=kernel)
            compiled, said = run_command(words, project, task["env"], left_over())
            if not compiled:
                break
        if compiled:
            same = not sweep and kernel.read_bytes() == best.read_bytes()
            both = [kernel] if same else [best, *kernels.values()]
            # ANY_ANSWER: a kernel with a part left out shows what that part costs
            quick = task | dict(longest=left_over(), env=task["env"] | {"ANY_ANSWER": "1"})
            times, said = time_kernels(quick, project, both, [case], min(3, task["rounds"]))
        record = dict(number=len(seen) + 1, round=job["round"], case=case, counts=compiled)
        if times:
            took = {name: median(t) for name, t in times[case].items()}
            record |= dict(milliseconds=took[str(kernel)], best=took[str(both[0])])
            if sweep:
                found = {value: took[str(k)] for value, k in kernels.items()}
                record |= dict(sweep=sweep, milliseconds=min(found.values()), values=found)
        seconds = time.time() - began
        record |= dict(seconds=round(seconds, 1), running=round(seconds - quiet.FREE[0] + free, 1))
        record |= dict(time=now())
        with open(log, "a", encoding="utf-8") as file:
            file.write(json.dumps(record) + "\n")
        facts = report(task, project, kernel, left_over()) if compiled and not sweep else ""
    left = f"Looks left: {left - compiled}."
    if not compiled:
        return f"It doesn't compile. That didn't use up a look. {left}\n{said}"
    if not times:
        return f"It failed or was far too slow. {left}\n{said}"
    mine, old = record["milliseconds"], record["best"]
    if sweep:
        rows = [f"  {value}: {ms:.3f} ms, {old / ms:.2f}x" for value, ms in found.items()]
        text = f"{case}, {sweep}, compared with the best so far ({old:.3f} ms):\n" + "\n".join(rows)
        return text + f"\nOnly a hint: answers not checked, one start, one size. {left}"
    text = f"{case}: {mine:.3f} ms. "
    if len(both) == 2:
        text += f"The best so far takes {old:.3f} ms, so this is {old / mine:.2f}x as fast. "
    else:
        text += "This is the best so far, unchanged. "
    text += f"Only a hint: answers not checked, one start, one size. {left}"
    return text + (f"\n{facts}" if facts else "")


def question(folder, file):
    """Ask agentic-compute-proofs about the math of an idea. It isn't a try."""
    run, job = folder.parent, read(folder / "job.json")
    allowed = read(run / "run.json").get("asks", 0)
    if (folder / "round.json").exists() or (folder / "finished.json").exists():
        return "This round is over."
    try:
        text = (folder / file).read_text(encoding="utf-8")
        tool, about = ask.kind(text)
    except (OSError, ValueError, SyntaxError) as error:
        return f"{file} can't be read: {error}"
    if not tool:
        return about
    with alone(short=True):
        seen = ask.read_log(run)
        left = allowed - sum(x["round"] == job["round"] and x["counts"] for x in seen)
        if left <= 0:
            return "No questions left in this round. Tries still work."
        kept = run / "questions" / f"{len(seen) + 1:03}.py"
        kept.parent.mkdir(exist_ok=True)
        kept.write_text(text, encoding="utf-8")
        began = time.time()
        worked, said = ask.answer(tool, kept)
        record = dict(number=len(seen) + 1, round=job["round"], tool=tool, about=about, answer=said)
        record |= dict(counts=worked, seconds=round(time.time() - began, 1), time=now())
        with open(run / "questions.jsonl", "a", encoding="utf-8") as log:
            log.write(json.dumps(record, ensure_ascii=False) + "\n")
    return f"{said}\n\nQuestions left: {left - worked}." + ("" if worked else " That one was free.")


def running_time(run):
    """Seconds of testing and timing in all of a run's rounds. Waiting for a quiet computer is free."""
    total = 0
    for name in ("attempts.jsonl", "looks.jsonl"):
        if (run / name).exists():
            log = (run / name).read_text(encoding="utf-8").splitlines()
            total += sum(x.get("running", x["seconds"]) for x in map(json.loads, log))
    return total


def over(run, about):
    """What an agent hears when the run's time on the chip is used up, else nothing."""
    if about.get("minutes") and running_time(run) >= 60 * about["minutes"]:
        return f"The {about['minutes']} minutes of running time are used up. Write lessons.json and finish."
    return ""


def plan_of(folder, known):
    """The agent's own words about this try, from try.json."""
    try:
        said = read(folder / "try.json")
        idea, lessons = said["idea"].strip(), said["lessons"]
        assert idea and isinstance(lessons, list)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, AssertionError):
        return None, 'Write try.json first: {"idea": "one plain line", "lessons": []}'
    if unknown := [x for x in lessons if x not in known]:
        return None, f"try.json names lessons you weren't given: {', '.join(map(str, unknown))}"
    return dict(idea=idea.splitlines()[0][:200], lessons=lessons), None


def attempt(folder):
    """Test and time the kernel in an agent's folder. Returns what the agent gets to read. Waiting
    for a quiet computer can take longer than an agent's patience. If it asks again meanwhile, it
    gets the answer to the try that is already running, and that isn't counted twice."""
    with open(folder / "try.lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            fcntl.flock(lock, fcntl.LOCK_EX)
            answer = folder / "answer.txt"
            return (
                answer.read_text("utf-8") if answer.exists() else "That try broke off. Try again."
            )
        (folder / "answer.txt").unlink(missing_ok=True)  # the last try's
        answer = one_try(folder)
        (folder / "answer.txt").write_text(answer, encoding="utf-8")
        return answer


def one_try(folder):
    run, job = folder.parent, read(folder / "job.json")
    about = read(run / "run.json")
    task, project = load_task(about["project"], about["chip"]), ROOT / about["project"]
    task["longest"] = about.get("longest", LONGEST)
    if (folder / "round.json").exists() or (folder / "finished.json").exists():
        return "This round is over."
    said, problem = plan_of(folder, job["lessons"])
    if problem:
        return problem
    with alone():
        log = read_log(run)
        mine = [a for a in log if a["round"] == job["round"]]
        used, errors = len(counted(mine)), len(mine) - len(counted(mine))
        if used >= about["tries"]:
            return "No tries left. Write lessons.json and finish."
        if used_up := over(run, about):
            return used_up
        start = project / task["start"]
        code = (folder / f"kernel{task['suffix']}").read_bytes()
        known = [("the starting kernel", start)]
        known += [(f"try {a['number']}", run / a["kernel"]) for a in counted(log)]
        for name, file in known:
            if file.read_bytes() == code:
                return f"This is exactly {name}. Change it first. That didn't use up a try."
        number = len(log) + 1
        kept = run / "attempts" / f"{number:02}{task['suffix']}"
        kept.parent.mkdir(exist_ok=True)
        shutil.copy(folder / f"kernel{task['suffix']}", kept)
        for header in start.parent.glob("*.h"):  # the original ones
            shutil.copy(header, kept.parent)
        began, free = time.time(), quiet.FREE[0]
        before, best = best_of(run, log, start)
        found = compile_test_time(task, project, kept, start, best)
        kind, speed, cases, times, gains, copy_off, trouble = found
        # Only the first start had the starting kernel in it, and it may be a lucky one
        if len(gains) > 1:
            usual = median(gains) / gains[0]
            speed, cases = speed * usual, {c: x * usual for c, x in cases.items()}
        if kind == "compile" and errors >= COMPILE_ERRORS * about["tries"]:
            kind = "wrong"  # the free compile errors are used up, so this one costs a try
        found_out = why(task, project, kept) if kind == "wrong" else ""
        record = dict(number=number, round=job["round"], **said, kind=kind, speed=speed)
        gain = median(gains) if gains else None
        kept_now = bool(gain and gain > needed(copy_off))
        checks = hidden_check(task, project, kept) if kept_now and "hidden" in task else {}
        fooled = checks.get("hidden") == "FAILED"
        kept_now = kept_now and not fooled
        record |= dict(gain=gain, gains=gains, copy_off=copy_off, kept=kept_now)
        record |= dict(cases=cases, milliseconds=times)
        record |= dict(kernel=f"attempts/{kept.name}", problem=trouble and trouble[-1500:])
        record |= checks | (dict(why=found_out) if found_out else {})
        seconds = time.time() - began
        record |= dict(seconds=round(seconds, 1), running=round(seconds - quiet.FREE[0] + free, 1))
        record |= dict(ended=time.time(), time=now())
        with open(run / "attempts.jsonl", "a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    left = about["tries"] - used - (kind != "compile")
    left = f"{left} {'try' if left == 1 else 'tries'} left."
    if kind == "compile":
        return f"Try {number} doesn't compile. That didn't use up a try. {left}\n{trouble}"
    if speed is None:
        what = "gives wrong answers" if kind == "wrong" else "failed while being timed"
        found_out = f"\n\n{found_out}" if found_out else ""
        return f"Try {number} {what}. {left}\n{trouble}{found_out}"
    if fooled:
        return (
            f"Try {number} passes your tests and is {speed:.2f}x as fast as the start, but it gives wrong answers in a "
            f"case your tests don't have. So it doesn't count, and the best before it stays. {left}"
        )
    lines = "\n".join(f"  {c}: {x:.2f}x, {times[c]:.2f} ms" for c, x in cases.items())
    than = f"{gain:.2f}x as fast as the best before it, which was at {before:.2f}x"
    if kept_now:
        than += ". It is the new best"
    elif gain > 1:
        than += (
            f". A new best needs more than {needed(copy_off):.3f}x here, because an exact copy of "
        )
        than += f"the best one came out up to {100 * (max(copy_off) - 1):.1f}% off. That one stays"
    else:
        than += ". That one stays the best"
    if len(gains) > 1:
        than += f". It was close, so this is the median of {len(gains)} fresh starts"
    facts = report(task, project, kept) if about.get("looks") else ""
    lines += f"\n{facts}" if facts else ""
    return f"Try {number} is right, and {speed:.2f}x as fast as the start. {left}\n{than}.\n{lines}"
