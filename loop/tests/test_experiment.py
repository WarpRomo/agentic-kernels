"""A whole made-up experiment, with a stand-in for the agent."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

LOOP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LOOP))
import experiment

ABOUT = """
project = "loop/tests/fake_kernel"
sources = ["rtx5060"]
targets = ["cpu"]
arms = ["nothing", "kernel", "lessons", "both"]
main = [["lessons", "nothing"], ["lessons", "kernel"]]
repeats = {repeats}
rounds = 2
tries = 2
starts = 2
seed = 1
"""


def call(work, *words, fails=False):
    command = [sys.executable, str(LOOP / "experiment.py"), *map(str, words)]
    env = os.environ | {"AGENT_KERNELS_WORK": str(work)}
    env.pop("AGENT_KERNELS_LOCK", None)
    env.pop("AGENT_ON_WINDOWS", None)
    env.setdefault("AGENT_KERNELS_SCRATCH", "none")
    done = subprocess.run(command, capture_output=True, text=True, env=env)
    assert (done.returncode != 0) == fails, done.stdout + done.stderr
    return done.stdout + done.stderr


def test_the_plan():
    about = dict(sources=["a", "b"], targets=["b", "c"], repeats=2, seed=3)
    about |= dict(arms=["nothing", "kernel", "lessons"])
    plan = experiment.make_plan(about)
    assert plan == experiment.make_plan(about)
    assert len(plan) == len({x["name"] for x in plan}) == 2 * (2 + 2 + 3)
    for repeat in (plan[:7], plan[7:]):
        assert {x["chip"] for x in repeat[:2]} == {"a", "b"}
        assert all(x["arm"] == "nothing" for x in repeat[:2])


def test_a_whole_experiment(tmp_path):
    file = tmp_path / "small.toml"
    file.write_text(ABOUT.format(repeats=1))
    (tmp_path / "plan").write_text("2 4\nwrong 8\n" + "3 6\n9 broken 12\n" * 4)
    agent = f"{sys.executable} {LOOP}/tests/fake_agent.py {tmp_path / 'plan'}"
    assert "Every run is over" in call(tmp_path, "run", file, "--agent", agent)

    plan = json.loads((tmp_path / "small" / "plan.json").read_text())["runs"]
    assert plan[0]["chip"] == "rtx5060" and len(plan) == 5
    for x in plan[1:]:  # each arm gets what it should, and nothing else
        folder = tmp_path / "small" / x["name"] / "round-1"
        gets_kernel, gets_lessons = x["arm"] in ("kernel", "both"), x["arm"] in ("lessons", "both")
        assert (folder / "other-chips/rtx5060/kernel.cu").exists() == gets_kernel
        notes, prompt = (folder / "notes.md").read_text(), (folder / "prompt.md").read_text()
        assert ("rtx5060/1" in notes) == gets_lessons
        assert ("other-chips" in prompt) == gets_kernel
        assert "arm" not in prompt.replace("harm", "")
        if gets_kernel:
            assert (folder / "other-chips/rtx5060/kernel.cu").read_text().strip() == "8"

    call(tmp_path, "race", file)
    call(tmp_path, "report", file)
    found = json.loads((tmp_path / "small" / "results.json").read_text())
    runs = [x for x in found["runs"] if x["chip"] == "cpu"]
    assert all(x["speed"] == pytest.approx(12) and x["compile_errors"] == 1 for x in runs)
    assert all(x["halfway"]["tries"] == 2 and x["halfway"]["tokens"] == 330 for x in runs)
    assert found["runs"][0]["wrong"] == 1 and len(found["lessons"]) == 2
    page = (tmp_path / "small" / "README.md").read_text()
    extra = {x["arm"]: x["extra_letters"] for x in runs}
    assert extra["nothing"] == 0 and extra["both"] == extra["kernel"] + extra["lessons"] > 0
    assert "came out 1.000x to 1.000x as fast" in page and "12.00x to 12.00x" in page
    assert "can't show which arm" in page and (tmp_path / "small" / "cpu.svg").exists()


def test_a_source_that_is_already_there(tmp_path):
    (tmp_path / "fast.cu").write_text("8")
    agent = f"{sys.executable} {LOOP}/tests/fake_agent.py {tmp_path / 'plan'}"
    about = ABOUT.format(repeats=1)
    first = tmp_path / "first.toml"  # a run to take lessons from
    first.write_text(about.replace('["nothing", "kernel", "lessons", "both"]', '["nothing"]'))
    (tmp_path / "plan").write_text("2 4\n8\n3\n6\n")
    call(tmp_path, "run", first, "--agent", agent)
    source = json.loads((tmp_path / "first" / "plan.json").read_text())["runs"][0]["name"]
    lessons = tmp_path / "first" / source / "lessons.json"

    about = about.replace('["nothing", "kernel", "lessons", "both"]', '["nothing", "both"]')
    about = about.replace("repeats = 1", "repeats = 3\nturns = true")
    about = about.replace('[["lessons", "nothing"], ["lessons", "kernel"]]', '[["both", "nothing"]]')
    about += f'[given.rtx5060]\nkernel = "{tmp_path / "fast.cu"}"\nlessons = "{lessons}"\n'
    file = tmp_path / "small.toml"
    file.write_text(about)
    (tmp_path / "plan").write_text("3 6\n12\n" * 6)
    assert "Every run is over" in call(tmp_path, "run", file, "--agent", agent)
    plan = json.loads((tmp_path / "small" / "plan.json").read_text())["runs"]
    assert [x["arm"] for x in plan] == ["nothing", "both"] * 3
    for x in plan:
        folder = tmp_path / "small" / x["name"] / "round-1"
        kernel, helped = folder / "other-chips/rtx5060/kernel.cu", x["arm"] == "both"
        assert kernel.exists() == helped and (not helped or kernel.read_text() == "8")
        assert ("rtx5060/1" in (folder / "notes.md").read_text()) == helped
    call(tmp_path, "race", file)
    call(tmp_path, "report", file)
    assert "Every repeat got the same" in (tmp_path / "small" / "README.md").read_text()


def test_looking_outside_stops_it(tmp_path):
    file = tmp_path / "small.toml"
    file.write_text(ABOUT.format(repeats=1))
    (tmp_path / "plan").write_text("2 peek 4\n8\n" + "3\n4\n" * 4)
    agent = ["--agent", f"{sys.executable} {LOOP}/tests/fake_agent.py {tmp_path / 'plan'}"]
    said = call(tmp_path, "run", file, *agent, fails=True)
    assert "agent-kernels/readme.md" in said and "use redo" in said
    name = json.loads((tmp_path / "small" / "plan.json").read_text())["runs"][0]["name"]
    call(tmp_path, "accept", file, "--name", name, "--why", "It read the README.")
    assert "Every run is over" in call(tmp_path, "run", file, *agent)
    call(tmp_path, "race", file)
    call(tmp_path, "report", file)
    assert "Harmless: It read the README." in (tmp_path / "small" / "README.md").read_text()


def test_it_asks_about_a_shared_scratch_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_KERNELS_SCRATCH", "")
    file = tmp_path / "small.toml"
    file.write_text(ABOUT.format(repeats=1))
    e = experiment.Experiment(file)
    monkeypatch.delenv("AGENT_KERNELS_SCRATCH")
    with pytest.raises(SystemExit, match="must not see each other"):
        e.step()


def test_redo(tmp_path):
    file = tmp_path / "small.toml"
    file.write_text(ABOUT.format(repeats=1))
    call(tmp_path, "run", file)
    name = json.loads((tmp_path / "small" / "plan.json").read_text())["runs"][0]["name"]
    call(tmp_path, "redo", file, "--name", name, "--why", "It looked outside.")
    assert (tmp_path / "small" / f"{name}-set-aside-1").exists()
    assert name in call(tmp_path, "run", file)
    file.write_text(ABOUT.format(repeats=2))
    assert "changed since" in call(tmp_path, "run", file, fails=True)


def test_chance():
    assert experiment.chance([2, 3, 4], [5, 6, 7]) == pytest.approx(2 / 20)
    assert experiment.chance([1, 2, 3, 4, 5], [6, 7, 8, 9, 10]) == pytest.approx(2 / 252)
    assert experiment.chance([2, 2, 2], [2, 2, 2]) == 1


def test_comparisons():
    about = dict(arms=["nothing", "kernel", "lessons"], repeats=5)
    about["main"] = [["lessons", "nothing"], ["lessons", "kernel"]]
    speeds = dict(nothing=[10, 11, 12, 13, 14], kernel=[20, 25, 30, 35, 40])
    speeds["lessons"] = [21, 24, 31, 34, 41]
    runs = [dict(arm=a, repeat=r, speed=x) for a, xs in speeds.items() for r, x in enumerate(xs, 1)]
    found = experiment.compare(runs, about).splitlines()
    assert "real difference" in found[4] and found[4].startswith("| lessons vs nothing")
    assert "not shown" in found[5] and "exploratory" in found[6]
    runs[-1]["speed"] = None  # it was wrong in the final race
    assert "1 runs gave wrong answers" in experiment.compare(runs, about)
