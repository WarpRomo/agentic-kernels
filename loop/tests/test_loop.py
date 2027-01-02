"""The loop from start to end, with a stand-in for the agent and a made-up kernel."""

import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from statistics import median

import pytest

LOOP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LOOP))
import attempt
import knowledge
import quiet
import setup

import loop

PROJECT = "loop/tests/fake_kernel"
FAKE = f"{sys.executable} {LOOP}/tests/fake_agent.py"


@pytest.fixture
def work(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_KERNELS_WORK", str(tmp_path))
    monkeypatch.delenv("AGENT_KERNELS_LOCK", raising=False)
    monkeypatch.delenv("AGENT_ON_WINDOWS", raising=False)
    monkeypatch.delenv("AGENT_KERNELS_PROOFS", raising=False)
    monkeypatch.delenv("AGENT_KERNELS_PROOFS_PYTHON", raising=False)
    return tmp_path


def call(*words, fails=False):
    command = [sys.executable, str(LOOP / "loop.py"), *map(str, words)]
    done = subprocess.run(command, capture_output=True, text=True, env=os.environ)
    assert (done.returncode != 0) == fails, done.stdout + done.stderr
    return done.stdout + done.stderr


def run(work, plan, *more, chip="cpu", name="a", rounds=2):
    (work / "plan").write_text(plan)
    agent = ["--agent", f"{FAKE} {work / 'plan'}"]
    said = call("run", PROJECT, chip, "--name", name, "--rounds", rounds, *agent, *more)
    log = [json.loads(x) for x in (work / name / "attempts.jsonl").read_text().splitlines()]
    return said, log, loop.rounds_done(work / name)


def test_why_an_answer_is_wrong_and_known_faults_reach_agents(work):
    _, log, _ = run(work, "2 wrong\n3", "--give", "nothing")
    assert [a.get("why") for a in log] == [None, "the third step goes wrong", None]
    first, second = [(work / "a" / f"round-{n}" / "notes.md").read_text() for n in (1, 2)]
    assert "Never use step three." in first and "the third step goes wrong" in second
    assert "known faults of this chip's tools" in (work / "a" / "round-1" / "prompt.md").read_text()


def test_others_get_the_chip_while_the_loop_waits_for_quiet(work, monkeypatch):
    path, seen = work / "the.lock", []
    monkeypatch.setenv("AGENT_KERNELS_LOCK", str(path))
    answers = iter(["processor 50%", None, None, None])
    monkeypatch.setattr(quiet, "busy", lambda: next(answers, None))

    def free():
        with open(path, "w") as other:
            try:
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return False
            return True

    monkeypatch.setattr(quiet.time, "sleep", lambda s: seen.append((s == quiet.ASIDE, free())))
    with attempt.alone():
        assert quiet.undisturbed(free, aside=attempt.aside) is False  # held again while timing
    assert seen[0] == (True, True) and not any(f for _, f in seen[1:]) and free()


def test_short_work_does_not_stand_behind_long_work(work, monkeypatch):
    monkeypatch.setenv("AGENT_KERNELS_LOCK", str(work / "the.lock"))
    wait = "import sys, time; sys.path.insert(0, sys.argv[1]); import attempt\n"
    wait += "with attempt.alone(short=sys.argv[2] == 'short'): print(sys.argv[2], flush=True)"
    with open(work / "order", "w") as order:
        with attempt.alone():
            jobs = []
            for kind in ("long", "long", "short"):
                jobs.append(
                    subprocess.Popen([sys.executable, "-c", wait, str(LOOP), kind], stdout=order)
                )
                time.sleep(1)
        assert all(j.wait(20) == 0 for j in jobs)
    assert (work / "order").read_text().split() == ["short", "long", "long"]


def test_questions_about_the_math(work, tmp_path, monkeypatch):
    tools = tmp_path / "proofs" / "tools"
    tools.mkdir(parents=True)
    for name, said in [("search", "BROKEN: x = [0.0]"), ("rounding", "ERROR: no")]:
        (tools / f"{name}.py").write_text(f'"""How to {name}."""\nprint("{said}")\n')
    said = call("run", PROJECT, "cpu", "--name", "b", "--asks", 1, fails=True)
    assert "AGENT_KERNELS_PROOFS" in said  # nobody there to answer
    monkeypatch.setenv("AGENT_KERNELS_PROOFS", str(tmp_path / "proofs"))
    call("run", PROJECT, "cpu", "--name", "a", "--asks", 1)
    folder = work / "a" / "round-1"
    assert "You have 1 questions" in (folder / "prompt.md").read_text()
    assert "How to search." in (folder / "questions.md").read_text()
    file = folder / "question.py"
    assert "can't be read" in call("ask", folder, "question.py")
    file.write_text("def before(x): ...\ndef after(x): ...\n")
    assert "docstring" in call("ask", folder, "question.py")
    file.write_text('"""How far off?"""\ndef kernel(x): ...\n')
    assert "That one was free" in call("ask", folder, "question.py")
    file.write_text('"""May I skip x?"""\ndef before(x): ...\ndef after(x): ...\n')
    assert "BROKEN: x = [0.0]" in call("ask", folder, "question.py")
    assert "No questions left" in call("ask", folder, "question.py")
    assert "- May I skip x? **BROKEN: x = [0.0]**" in loop.notes(work / "a")[0]


def test_a_run(work):
    said, log, rounds = run(work, "2 wrong 4\n4.08 broken 8")
    assert "8.00x the start" in said and "2 rounds done" in said
    assert [a["kind"] for a in log] == ["ok", "wrong", "ok", "ok", "compile", "ok"]
    assert [a["gain"] and round(a["gain"], 2) for a in log] == [2, None, 2, 1.02, None, 1.96]
    assert [r["tries"] for r in rounds] == [3, 2]  # what didn't compile isn't counted
    lessons = knowledge.load(work / "a" / "lessons.json")
    assert [x["evidence"][0]["effect"] for x in lessons] == ["helped", "helped"]
    assert lessons[0]["verdicts"][0]["verdict"] == "carried over"  # from round 2
    subprocess.run([sys.executable, str(LOOP / "report.py"), str(work / "a")], check=True)
    assert "doesn't compile" in (work / "a" / "README.md").read_text()
    notes = (work / "a" / "round-2" / "notes.md").read_text()
    assert "Make it wrong (wrong: it is wrong)" in notes and "The best is try 3" in notes
    tries = sorted(p.read_text().strip() for p in (work / "a" / "round-2" / "tries").glob("*.cpp"))
    assert (
        tries == ["2", "4", "wrong"]
        and "`tries/`" in (work / "a" / "round-2" / "prompt.md").read_text()
    )
    assert not (work / "a" / "round-1" / "tries").exists()


def test_checks_for_people_only(work):
    said, log, rounds = run(work, "2 7\n3\n8", rounds=3)
    results = [[(h["kernel"], h["result"]) for h in r.get("hidden", [])] for r in rounds]
    assert results == [
        [("01.cpp", "passed"), ("02.cpp", "FAILED")],
        [("03.cpp", "passed")],
        [("04.cpp", "passed")],
    ]
    assert [a["kept"] for a in log] == [True, False, True, True]
    assert "failed the hidden checks: try 2." in said and "The best kernel passed" in said
    assert "a case your tests don't have" in (work / "a" / "round-2" / "notes.md").read_text()
    subprocess.run([sys.executable, str(LOOP / "report.py"), str(work / "a")], check=True)
    assert "failed the hidden checks" in (work / "a" / "README.md").read_text()
    for name in ("notes.md", "prompt.md"):
        text = (work / "a" / "round-2" / name).read_text()
        assert "unlucky" not in text and "idden" not in text


def test_a_right_kernel_beats_a_faster_wrong_one(work):
    """7 is wrong in a hidden check. 5 is slower, but right, and comes later in the same round."""
    said, log, _ = run(work, "2 7 5", rounds=1)
    assert [a["kept"] for a in log] == [True, False, True]
    assert "The best kernel passed" in said


@pytest.mark.parametrize(
    "ratios, gain, starts",
    [
        ([1.5], 1.5, 1),
        ([0.8], 0.8, 1),
        ([1.04, 0.98, 0.99], 0.99, 3),
        ([0.97, 1.02, 1.03], 1.02, 3),
    ],
)
def test_close_calls_are_timed_again(monkeypatch, ratios, gain, starts):
    """One lucky start isn't enough to become the best."""
    left = iter(ratios)

    def times(task, project, kernels, cases, rounds):
        ratio = next(left)
        drift = [1, 1.3, 1.6]  # a clock that drops hits both alike
        assert "copy" in kernels
        return {"x": {k: [d / (ratio if k == "new" else 1) for d in drift] for k in kernels}}, None

    monkeypatch.setattr(attempt, "time_kernels", times)
    task = dict(cases=["x"], rounds=3)
    _, gains, errors, _ = attempt.compare(task, None, "new", "start", "best", "copy")
    assert errors == [1] * starts
    assert len(gains) == starts and median(gains) == pytest.approx(gain)


@pytest.mark.parametrize("copy, gain, best", [(1.0, 1.02, 1.02), (1.05, 1.02, 1), (1.0, 1.005, 1)])
def test_a_gain_must_beat_the_copy(work, monkeypatch, copy, gain, best):
    """An exact copy of the best kernel races too. A gain no larger than its error is no gain."""
    loop.create(work / "g", PROJECT, "cpu", 1, 4, 0)
    folder, _ = loop.advance(work / "g")
    (folder / "try.json").write_text('{"idea": "x", "lessons": []}')
    (folder / "kernel.cpp").write_text("2")

    def times(task, project, kernels, cases, rounds):
        speed = lambda k: copy if "copy-of" in str(k) else gain if "01" in str(k) else 1  # noqa: E731
        return {"x": {str(k): [1 / speed(k)] * 3 for k in kernels}}, None

    monkeypatch.setattr(attempt, "time_kernels", times)
    said = attempt.one_try(folder)
    assert loop.best(work / "g")[0] == pytest.approx(best)
    assert ("new best needs more" in said) == (best == 1)
    assert [p.name for p in (work / "g" / "attempts").iterdir()] == ["01.cpp"]  # the copy is gone


def test_an_unchanged_kernel_costs_nothing(work):
    call("run", PROJECT, "cpu", "--name", "u", "--rounds", 1)
    folder = work / "u" / "round-1"
    (folder / "try.json").write_text('{"idea": "x", "lessons": []}')
    assert "exactly the starting kernel" in call("try", folder)
    (folder / "kernel.cpp").write_text("2")
    assert "3 tries left" in call("try", folder)
    assert "exactly try 1" in call("try", folder)
    assert len(attempt.read_log(work / "u")) == 1


def test_status_notices_a_stuck_agent(work):
    call("run", PROJECT, "cpu", "--name", "s", "--rounds", 1)
    folder = work / "s" / "round-1"
    said = call("status", work / "s")
    assert "0 of 1 rounds done" in said and "0 of 4 tries used" in said and "stuck" not in said
    for file in folder.rglob("*"):
        os.utime(file, (time.time() - 1800,) * 2)
    assert "30 minutes. Look at the agent" in call("status", work / "s")
    with open(folder / "try.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert "one is running" in call("status", work / "s")


def test_a_kernel_that_hangs_is_stopped():
    worked, said = attempt.run_command(["sleep", "9"], ".", {}, seconds=0.2)
    assert not worked and "probably hangs" in said


def test_a_sick_chip_stops_everything(work):
    """It isn't the kernel's fault for sure, so no try is used up, and the round stays open."""
    call("run", PROJECT, "cpu", "--name", "s", "--rounds", 1)
    folder = work / "s" / "round-1"
    (folder / "kernel.cpp").write_text("sick")
    (folder / "try.json").write_text('{"idea": "x", "lessons": []}')
    said = call("try", folder, fails=True)
    assert "needs someone" in said and "not well" in said
    assert not (work / "s" / "attempts.jsonl").exists()
    (folder / "kernel.cpp").write_text("2")
    assert "3 tries left" in call("try", folder)


def test_tries_run_out(work):
    _, log, _ = run(work, "2 3 4 5", "--tries", "2", rounds=1)
    assert [a["speed"] for a in log] == pytest.approx([2, 3])


def test_too_many_compile_errors_cost_tries(work):
    _, log, _ = run(work, " ".join(["broken"] * 9), "--tries", "1", rounds=1)
    assert [a["kind"] for a in log] == ["compile"] * 3 + ["wrong"]


def test_stops_without_gains(work):
    said, _, rounds = run(work, "2\n2\n1.5\n9", rounds=4)
    assert "brought nothing" in said and len(rounds) == 3


def test_an_agent_that_leaves(work):
    _, log, rounds = run(work, "2 leave\n3")
    assert not rounds[0]["finished"] and rounds[1]["finished"] and len(log) == 2


def test_transcript(work):
    _, log, rounds = run(work, "2 3\npeek 4")
    assert rounds[0]["outside"] == [] and len(rounds[1]["outside"]) == 1
    assert rounds[0]["tokens"] == 330
    per_try = rounds[0]["transcript"]["per_try"]
    assert [per_try[str(a["number"])]["new"] for a in log[:2]] == [200, 300]
    said = call("status", work / "a", "--transcript", work / "a" / "round-1" / "transcript.jsonl")
    assert said.startswith("330 new tokens")


def test_which_model_an_agent_was(tmp_path):
    line = dict(type="assistant", version="2.1.358", message=dict(model="claude-opus-5-6"))
    (tmp_path / "log").write_text(json.dumps(line) + "\nno json\n" + json.dumps(line))
    assert loop.made_with(tmp_path / "log") == dict(model=["claude-opus-5-6"], version=["2.1.358"])


def test_lessons_on_another_chip(work, monkeypatch):
    run(work, "2", chip="rtx5060", name="first", rounds=1)
    monkeypatch.setattr(knowledge, "BASE", work / "knowledge.json")
    base = []
    first = f"{PROJECT}/rtx5060/1"
    assert knowledge.merge(base, work / "first") == [first]
    assert knowledge.merge(base, work / "first") == []  # twice is safe

    loop.create(work / "second", PROJECT, "cpu", 1, 4, 0, base)
    _, log, _ = run(work, f"use:{first} 2 use:{first} 2 3", name="second")
    assert [a["lessons"] for a in log] == [[first], [first], []]
    assert knowledge.merge(base, work / "second") == [f"{PROJECT}/cpu/1"]
    assert (
        knowledge.measured(base[0])
        == "rtx5060: helped (2.00x); cpu: helped (2.00x), no effect (1.00x)"
    )
    assert base[0]["verdicts"][0]["chip"] == "cpu"
    assert [x["id"] for x in knowledge.choose(base, PROJECT, "cpu", ["rtx5060"])] == [first]


def lesson(kind, *evidence):
    said = [dict(chip=c, run=r, number=n, gain=g, effect=e) for c, r, n, g, e in evidence]
    words = dict(
        id="k/a/1", kernel="k", learned_on="a", lesson="x", why="x", how="x", holds_when="x"
    )
    return words | dict(kind=kind, evidence=said, verdicts=[])


def test_status_comes_from_other_runs():
    first = ("a", "one", 1, 2.0, "helped")
    say = lambda *more, kind="do": knowledge.status(lesson(kind, first, *more))  # noqa: E731
    assert say() == "seen in one run only"
    assert say(("a", "one", 2, 1.5, "helped")) == "seen in one run only"  # its own run
    assert "repeated on the same chip, in 1 of 1" in say(("a", "two", 1, 1.2, "helped"))
    mixed = say(("b", "two", 1, 1.2, "helped"), ("b", "three", 1, 0.7, "hurt"))
    assert mixed == "held on another chip, b, in 1 of 2 later tries"
    assert "DID NOT HELP AGAIN in 1 later tries, on b" in say(("b", "two", 1, 1.0, "no effect"))
    assert "don't test it" in say(("b", "two", 1, 1.2, "helped"), kind="avoid")


def test_lessons_that_failed_come_last_and_say_so():
    failed = lesson("do", ("a", "one", 1, 9.0, "helped"), ("b", "two", 1, 1.0, "no effect"))
    fine = lesson("do", ("a", "three", 1, 1.1, "helped")) | dict(id="k/a/2")
    twin = lesson("do", ("a", "three", 1, 1.1, "helped")) | dict(id="k/a/3")
    found = knowledge.choose([failed, fine, twin], "k", "b")
    assert [x["id"] for x in found] == ["k/a/2", "k/a/3", "k/a/1"]
    text = knowledge.write(found)
    assert "DID NOT HELP AGAIN" in text and "The same tries also used k/a/3" in text


def test_port(work, monkeypatch):
    """A kernel and its lessons go to another chip with one command."""
    said = call("port", PROJECT, "--from", "rtx5060", "--to", "cpu", "--name", "p", "--rounds", 1)
    assert "plain.cu from rtx5060 and 0 lessons" in said and "only the kernel moves" in said
    assert (work / "p" / "round-1" / "other-chips" / "rtx5060" / "kernel.cu").exists()
    again = call("port", PROJECT, "--from", "rtx5060", "--to", "cpu", "--name", "p")
    assert str(work / "p" / "round-1") in again
    said = call("port", PROJECT, "--from", "rtx5060", "--to", "abacus", "--name", "q", fails=True)
    assert "no section [abacus]" in said and not (work / "q").exists()


def test_setup(monkeypatch):
    ok, said = setup.try_out(PROJECT, "cpu")
    assert ok and "ready" in said
    assert "no section [abacus]" in setup.unfinished(PROJECT, "abacus")[0]
    assert "template/" in setup.unfinished("nowhere", "cpu")[0]
    assert "package numpy isn't" in setup.in_words("ModuleNotFoundError: No module named 'numpy'")
    task = dict(find="echo Some Chip", env={})
    assert setup.find_chip(task) == (True, "Some Chip")
    assert not setup.find_chip(dict(find="false", env={}))[0]
    assert not setup.find_chip(dict(find="no-such-program", env={}))[0]


def test_every_project_is_finished():
    for project in setup.projects():
        for chip in setup.sections(LOOP.parent / project / "task.toml"):
            assert chip == "all" or not setup.unfinished(project, chip)


def test_lessons_from_a_wrong_run_stay_out(work):
    run(work, "2", name="first", rounds=1)
    (work / "first" / "do-not-merge.txt").write_text("The times were wrong.")
    base = []
    with pytest.raises(SystemExit, match="times were wrong"):
        knowledge.merge(base, work / "first")
    assert base == []


def test_by_hand(work):
    """The way a coding agent drives it."""
    said = call("run", PROJECT, "cpu", "--name", "b", "--rounds", 1)
    folder = work / "b" / "round-1"
    assert "Start one new subagent" in said and str(folder / "prompt.md") in said
    assert str(folder) in call("run", PROJECT, "cpu", "--name", "b")  # nothing lost, nothing new
    assert "try.json first" in call("try", folder)
    (folder / "kernel.cpp").write_text("2")
    (folder / "try.json").write_text('{"idea": "x", "lessons": ["made-up"]}')
    assert "weren't given: made-up" in call("try", folder)
    (folder / "try.json").write_text('{"idea": "x", "lessons": []}')
    assert "is right" in call("try", folder)
    assert "can't be read" in call("finish", folder)
    bad = dict(kind="do", lesson="x" * 251, why="y", how="h", holds_when="z", tries=[9])
    (folder / "lessons.json").write_text(json.dumps(dict(new=[bad], given=[])))
    said = call("finish", folder)
    assert "251 letters" in said and "your own tries" in said
    call("used", folder, 1234)
    assert "Stopped: 1 rounds done" in call("run", PROJECT, "cpu", "--name", "b")


def test_a_broken_start_is_refused(work, monkeypatch):
    start = LOOP / "tests/fake_kernel/kernels/plain.cu"
    old = start.read_text()
    try:
        start.write_text("wrong")
        said = call("run", PROJECT, "rtx5060", "--name", "c", fails=True)
    finally:
        start.write_text(old)
    assert "it is wrong" in said and not (work / "c").exists()


@pytest.mark.parametrize(
    "tool, given, flagged",
    [
        ("Read", {"file_path": "/w/run/round-1/reference/x.py"}, False),
        ("Read", {"file_path": "/w/run/round-1/../run.json"}, True),
        ("Read", {"file_path": "/tmp/other.py"}, True),
        ("Read", {"file_path": "/home/run/round-10/kernel.cpp"}, True),
        ("Read", {"file_path": "C:\\code\\agent-kernels\\README.md"}, True),
        ("Grep", {"pattern": "a / b // c", "path": "/w/run/round-1"}, False),
        ("Bash", {"command": f"python {LOOP}/loop.py try /w/run/round-1 2>/dev/null"}, False),
        ("Bash", {"command": "cd /w/run/round-1 && ls .."}, True),
        ("Bash", {"command": "cat ../round-2/kernel.cpp"}, True),
        (
            "Write",
            {"file_path": "/w/run/round-1/kernel.cpp", "content": "#include </usr/x>"},
            False,
        ),
        ("WebSearch", {"query": "fast attention"}, True),
        ("mcp__browser__navigate", {"url": "example.com"}, True),
        ("Agent", {"prompt": "help"}, True),
        ("Bash", {"command": "curl -s example.com"}, True),
        ("Bash", {"command": "git log -p"}, True),
        ("Bash", {"command": "gh search code attention"}, True),
        ("Bash", {"command": "python -c 'import urllib.request'"}, True),
        ("Bash", {"command": "grep -n digits kernel.cpp"}, False),
        ("Edit", {"file_path": "/w/run/round-1/kernel.cpp", "new_string": "// git curl"}, False),
        ("Bash", {"command": "cat $HOME/notes.md"}, True),
        ("Bash", {"command": 'cd "$(dirname "$PWD")" && ls'}, True),
        ("Bash", {"command": "find / -name '*.cu'"}, True),
        ("Write", {"file_path": "/w/run/round-1/a.py", "content": "Path(__file__).parent"}, False),
        ("Bash", {"command": "cd && ls"}, True),
        ("Bash", {"command": "cd /w/run/round-1 && grep -n 'a / b' kernel.cpp"}, False),
        ("Write", {"file_path": "/w/run/round-1/a.py", "content": "open('/home/x/k.cu')"}, True),
        ("Write", {"file_path": "/w/run/round-1/a.py", "content": "Path.home().glob('*')"}, True),
        (
            "Write",
            {"file_path": "/w/run/round-1/a.sh", "content": "#!/bin/sh\nls /w/run/round-1"},
            False,
        ),
    ],
)
def test_looking_outside_is_noticed(monkeypatch, tool, given, flagged):
    monkeypatch.delenv("AGENT_ON_WINDOWS", raising=False)
    assert bool(loop.outside([(0, {}, [(tool, given)])], Path("/w/run/round-1"))) == flagged


def test_a_shared_scratch_folder_is_emptied(work, monkeypatch):
    """What one agent leaves there, the next one can't find."""
    shared = work / "shared"
    shared.mkdir()
    (shared / "old.py").write_text("from someone else")
    monkeypatch.setenv("AGENT_KERNELS_SCRATCH", str(shared))
    call("run", PROJECT, "cpu", "--name", "z", "--rounds", 2)
    assert not list(shared.iterdir())
    assert (work / "z" / "left-behind" / "before-round-1" / "old.py").exists()
    (shared / "mine.py").write_text("x")
    call("run", PROJECT, "cpu", "--name", "z")  # asking again while the agent works
    assert (shared / "mine.py").exists()
    call("used", work / "z" / "round-1", 5)
    assert not list(shared.iterdir())
    assert loop.rounds_done(work / "z")[0]["left_behind"] == ["mine.py"]
    look = lambda own: loop.outside(  # noqa: E731
        [(0, {}, [("Bash", {"command": f"cat {shared}/a.py"})])], work / "z" / "round-1", own
    )
    assert look(None) and not look(str(shared))


def test_code_is_not_a_place():
    code = {"command": r"python - <<'E'" + "\nprint('a\\nb') // /if\nE"}
    assert not loop.outside([(0, {}, [("Bash", code)])], Path("/w/run/round-1"))


def test_own_places_on_windows(monkeypatch):
    monkeypatch.setattr(loop, "shown", lambda path: "D:\\w\\run\\round-1")
    look = lambda command: loop.outside(  # noqa: E731
        [(0, {}, [("Bash", {"command": command})])], Path("/mnt/d/w/run/round-1")
    )
    assert not look("cd /d/w/run/round-1; cat notes.md") and look("cat /d/w/run/round-2/notes.md")
    assert not look("cat /c/temp/tasks/b0iq.output") and look("cat /c/temp/tasks/*.output")


def test_reason():
    said = (
        "E       NotAllowed: It uses 4800 bytes\nE       more\nFAILED tests/t.py::test_a[/x/02.c-1]"
    )
    assert loop.reason(dict(problem=said)) == "test_a: NotAllowed: It uses 4800 bytes"
    assert loop.reason(dict(problem="one\nstopped after 9 seconds")) == "stopped after 9 seconds"
    assert loop.reason(dict(problem=None)) == "no message"


def test_waits_for_quiet(monkeypatch, capsys):
    seen = iter(["GPU 90%", None, "GPU 80%", None, None, None])
    monkeypatch.setattr(quiet, "busy", lambda: next(seen))
    quiet.wait(looks=3, pause=0)
    assert next(seen, "used up") == "used up" and "Waiting" in capsys.readouterr().out


def test_times_again_when_disturbed(monkeypatch):
    answers = iter([None] * 3 + ["GPU 90%"] * 5 + [None] * 3 + ["processor 50%", None])
    monkeypatch.setattr(quiet, "busy", lambda: next(answers))
    monkeypatch.setattr(quiet.time, "sleep", lambda s: None)
    runs = []
    assert quiet.undisturbed(lambda: runs.append(1) or len(runs)) == 2


def test_asking_twice_counts_once(work):
    """An agent whose command timed out asks again while the first one is still running."""
    call("run", PROJECT, "cpu", "--name", "d", "--rounds", 1)
    folder = work / "d" / "round-1"
    (folder / "try.json").write_text('{"idea": "x", "lessons": []}')
    (folder / "kernel.cpp").write_text("2")
    (work / "chip.lock").touch()
    with open(work / "chip.lock", "w") as lock:  # keeps the first one waiting
        fcntl.flock(lock, fcntl.LOCK_EX)
        command = [sys.executable, str(LOOP / "loop.py"), "try", str(folder)]
        both = []
        for _ in range(2):
            both.append(subprocess.Popen(command, stdout=subprocess.PIPE, text=True))
            time.sleep(1)
    said = [p.communicate()[0] for p in both]
    assert said[0] == said[1] and "3 tries left" in said[0]
    assert len((work / "d" / "attempts.jsonl").read_text().splitlines()) == 1


def test_a_look_can_sweep_one_number(work):
    call("run", PROJECT, "cpu", "--name", "a", "--rounds", 2, "--looks", 2)
    folder = work / "a" / "round-1"
    assert "--sweep" in (folder / "prompt.md").read_text()
    (folder / "kernel.cpp").write_text("#define M 3")
    said = call("look", folder, "--sweep", "M=2,3,9")
    assert "2: 6.000 ms, 2.00x" in said and "9: 1.333 ms, 9.00x" in said and "Looks left: 1" in said
    assert (folder / "kernel.cpp").read_text() == "#define M 3"
    assert "It isn't there" in call("look", folder, "--sweep", "N=2,3")  # these cost nothing
    assert "2 to 6 whole numbers" in call("look", folder, "--sweep", "M=fast")
    (folder / "kernel.cpp").write_text("M 3\nM 4")
    assert "2 times" in call("look", folder, "--sweep", "M=2,3")
    assert "Looks left: 0" in call("look", folder)


def test_what_a_sweep_changes():
    for text in ("#define M 6 // M rows", "int M = 6;", "// ROWS M:6 K:8"):
        changed = attempt.variants(text, "M=4,10")
        assert changed == {x: text.replace("6", x) for x in ("4", "10")}
    assert attempt.variants("// ROWS 64:10 128:6", "ROWS 64=12,8")["12"] == "// ROWS 64:12 128:6"
    assert isinstance(attempt.variants("float M = 6.5; int MM = 6;", "M=1,2"), str)


def test_running_time_has_a_limit(work):
    """It counts for all rounds together, tries and looks, and waiting for a quiet computer is free."""
    call("run", PROJECT, "cpu", "--name", "a", "--rounds", 2, "--looks", 2, "--minutes", 5)
    folder = work / "a" / "round-1"
    assert (
        "have 5 minutes of tests and timings, and 0 are used" in (folder / "prompt.md").read_text()
    )
    (folder / "kernel.cpp").write_text("3")
    assert "3.00x as fast" in call("look", folder)
    log = work / "a" / "looks.jsonl"
    seen = json.loads(log.read_text())
    assert 0 <= seen["running"] <= seen["seconds"]
    log.write_text(json.dumps(seen | dict(seconds=900, running=299)) + "\n")
    assert "Looks left: 0" in call("look", folder)
    log.write_text(json.dumps(seen | dict(running=300)) + "\n")
    assert "minutes of running time are used up" in call("look", folder)
    (folder / "try.json").write_text('{"idea": "late", "lessons": []}')
    assert "minutes of running time are used up" in call("try", folder)
    (folder / "round.json").write_text('{"tokens": 1, "gained": true}')
    assert "minutes of running time" in loop.why_stop(work / "a")


def test_waiting_and_spoiled_timings_are_free(monkeypatch):
    import quiet

    clock, uses = [0.0], iter([None] * 3 + ["GPU 90%"] * 5 + [None] * 9)
    monkeypatch.setattr(quiet.time, "time", lambda: clock[0])
    monkeypatch.setattr(quiet.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    monkeypatch.setattr(quiet, "busy", lambda: next(uses))
    monkeypatch.setattr(quiet, "FREE", [0.0])
    quiet.undisturbed(lambda: clock.__setitem__(0, clock[0] + 100))
    assert clock[0] - quiet.FREE[0] == 100  # ran twice, and only the second one counts


def test_a_look_is_not_a_try(work):
    call("run", PROJECT, "cpu", "--name", "a", "--rounds", 2, "--looks", 2)
    folder = work / "a" / "round-1"
    assert "look " in (folder / "prompt.md").read_text()
    (folder / "kernel.cpp").write_text("3")
    said = call("look", folder)
    assert "3.00x as fast" in said and "3 registers left" in said and "Looks left: 1" in said
    (folder / "kernel.cpp").write_text("broken")
    assert "Looks left: 1" in call("look", folder)
    (folder / "kernel.cpp").write_bytes((LOOP / "tests/fake_kernel/kernels/plain.cpp").read_bytes())
    assert "unchanged" in call("look", folder, "--case", "large one")
    assert "Choose one" in call("look", folder, "--case", "new")  # a size agents never hear about
    assert "No looks left" in call("look", folder)
    assert not (work / "a" / "attempts.jsonl").exists()
    assert "0 of 4 tries used" in call("status", work / "a")


def test_a_long_run_keeps_a_journal(work):
    call("run", PROJECT, "cpu", "--name", "a", "--rounds", 3, "--long")
    about = attempt.read(work / "a" / "run.json")
    assert about["tries"] == 10 and about["looks"] == 40 and about["journal"]
    first = work / "a" / "round-1"
    assert "`journal.md`" in (first / "prompt.md").read_text()
    (first / "journal.md").write_text("Loads are the limit.")
    loop.close(first, 5)
    call("run", PROJECT, "cpu", "--name", "a")
    second = work / "a" / "round-2"
    assert (second / "journal.md").read_text() == "Loads are the limit."


def test_nothing_new_without_looks(work):
    call("run", PROJECT, "cpu", "--name", "a", "--looks", 0)
    prompt = (work / "a" / "round-1" / "prompt.md").read_text()
    assert "Quick looks" not in prompt and "journal" not in prompt
    assert "No looks left" in call("look", work / "a" / "round-1")


def test_the_token_limit_counts_what_was_loaded_again():
    """An agent's own number once said 115,000 where its log showed 1,001,464."""
    log = {"total": {"new": 900_000, "written": 100_000, "again": 9_000_000}}
    assert loop.used_by({"tokens": 115_000, "transcript": log}) == 1_000_000
    assert loop.used_by({"tokens": 115_000}) == 115_000
    assert loop.used_by({"tokens": None}) == 0
