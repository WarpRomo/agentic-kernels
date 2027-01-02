"""Test and time our finished NVIDIA kernels on another NVIDIA GPU, next to the public ones. One command, no questions.

python3 tools/other_gpu.py --hours 3 --out ~/results --gpu H100

It installs fixed versions into --out, tests the kernels, and then times every size in five fresh starts. Every
result is its own file, written as soon as it's there. If it stops, the same command goes on from there. What no longer
fits into --hours is left out, and the end says so. Needs Linux, git, g++ and Python 3.11 or newer with venv.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from math import prod
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
TORCH = "https://download.pytorch.org/whl/cu132"
sys.path.insert(0, str(ROOT / "loop"))
import attempt  # noqa: E402

FLA = (
    "git+https://github.com/fla-org/flash-linear-attention@5f3f99b3ffb27f0ea7e94c6f90e49a383341fd87"
)
VERSIONS = {
    "torch": "2.16.0",
    "triton": "3.9.0",
    "numpy": "2.5.5",
    "pytest": "9.2.0",
    "nvidia-cuda-nvcc": "13.2.86",
    "nvidia-nvvm": "13.2.86",
    "einops": "0.8.2",
    "transformers": "5.27.1",
    "flash-qla": "0.1.4",
}
STARTS, QUIET = 5, 300  # seconds to wait for a quiet GPU before it gives up

# What has to be right before anything is timed: name, folder, pytest's words, minutes to expect
TESTS = [
    ("flash-attention", "flash-attention", "tests --impl v3", 4),
    ("flash-attention-hidden", "flash-attention", "hidden --impl v3", 4),
    ("sampler", "sampler", "tests --impl v2", 4),
    ("gated-deltanet-v6", "gated-deltanet", "tests --impl v6", 4),
    ("gated-deltanet-v5", "gated-deltanet", "tests --impl v5", 4),
    ("gated-deltanet-v6-hidden", "gated-deltanet", "hidden --impl v6", 6),
    ("gated-deltanet-v5-hidden", "gated-deltanet", "hidden --impl v5", 6),
]

LENGTHS = (512, 1024, 2048, 4096, 8192)
FLASH = [f"{n} x{d}{c}" for d in (64, 128) for c in ("", " causal") for n in LENGTHS]
DELTA = [
    f"{b}x {n} tokens, {h} heads"
    for b, n in ((1, 1024), (1, 4096), (1, 16384), (1, 32768), (4, 4096), (16, 1024))
    for h in (16, 32)
]
MANY, FEW = ["zipf top-p .9"], ["peaked top-p .95", "peaked top-k 20 top-p .95", "zipf top-k 50"]

# name: folder, the race, the option that picks a size, sizes, ours, rivals, minutes per size to expect
RACES = {
    "flash-attention": (
        "flash-attention",
        "bench.bench --rounds 30 --impl v3 v3:again pytorch-flash pytorch-cudnn",
        "--case",
        FLASH,
        "v3",
        ["pytorch-flash", "pytorch-cudnn"],
        0.5,
    ),
    "gated-deltanet": (
        "gated-deltanet",
        "bench.bench --rounds 30 --impl v6 v6:again v5 v5:again flashqla fla",
        "--case",
        DELTA,
        "v6",
        ["flashqla", "fla"],
        0.7,
    ),
    "sampler-many-kept": (
        "sampler",
        "bench.bench --repeats 30 --impl v2 v2:again vllm",
        "--scenario",
        MANY,
        "v2",
        ["vllm"],
        0.7,
    ),
    "sampler-few-kept": (
        "sampler",
        "bench.bench --repeats 30 --impl v2 v2:again vllm",
        "--scenario",
        FEW,
        "v2",
        ["vllm"],
        0.7,
    ),
}


def say(words):
    print(time.strftime("%H:%M:%S ") + words, flush=True)


def smi(fields):
    words = ["nvidia-smi", "-i", "0", f"--query-gpu={fields}", "--format=csv,noheader,nounits"]
    return subprocess.run(words, capture_output=True, text=True, check=True).stdout.strip()


def python(out):
    return out / "venv" / "bin" / "python"


def install(out):
    done = out / "installed.json"
    if not done.exists():
        say("Installing. This takes about 10 minutes, mostly PyTorch.")
        if not python(out).exists():
            subprocess.run([sys.executable, "-m", "venv", out / "venv"], check=True)
        pip = [python(out), "-m", "pip", "install", "-q"]
        others = [f"{name}=={v}" for name, v in VERSIONS.items() if name != "torch"]
        torch = f"torch=={VERSIONS['torch']}"
        subprocess.run([*pip, torch, "--index-url", TORCH], check=True)
        subprocess.run([*pip, *others], check=True)
        subprocess.run([*pip, "--no-deps", FLA], check=True)
    ask = "import json,sys; from importlib.metadata import version; "
    ask += "print(json.dumps({x: version(x) for x in sys.argv[1:]}))"
    said = subprocess.run(
        [python(out), "-c", ask, *VERSIONS], capture_output=True, text=True, check=True
    )
    found = json.loads(said.stdout)
    wrong = {n: v for n, v in found.items() if v.partition("+")[0] != VERSIONS[n]}
    if wrong:
        raise SystemExit(f"Other versions than expected: {wrong}")
    done.write_text(json.dumps(found, indent=1))


def machine(out, gpu):
    """Write down what this is, and stop if it isn't what was ordered."""
    name = smi("name")
    if gpu.lower() not in name.lower():
        raise SystemExit(f"This is a {name}, not a {gpu}.")
    fields = (
        "name driver_version vbios_version memory.total power.limit clocks.max.sm clocks.max.mem"
    )
    fields += " clocks.sm clocks.mem temperature.gpu ecc.mode.current mig.mode.current"
    git = ["git", "-C", str(ROOT)]
    commit = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True)
    changed = subprocess.run([*git, "status", "--porcelain"], capture_output=True, text=True)
    about = {f: smi(f) for f in fields.split()}
    about |= dict(commit=commit.stdout.strip(), changed_files=bool(changed.stdout.strip()))
    about |= dict(time=time.strftime("%Y-%m-%d %H:%M:%S %z"), cores=os.cpu_count())
    with open(out / "machine.jsonl", "a") as file:
        file.write(json.dumps(about) + "\n")
    say(f"{name}, driver {about['driver_version']}, {about['power.limit']} W")


def wait_until_quiet():
    """Nobody else may use the GPU. Three looks in a row at 5% or less."""
    began, calm = time.time(), 0
    while calm < 3:
        calm = calm + 1 if int(smi("utilization.gpu")) <= 5 else 0
        if time.time() - began > QUIET:
            raise SystemExit(f"Something else has used the GPU for {QUIET} seconds. Nothing timed.")
        time.sleep(1)


def environment(out):
    """Only what the programs need, so nothing of the user's gets into a log."""
    keep = {k: os.environ[k] for k in ("HOME", "LD_LIBRARY_PATH") if k in os.environ}
    tools = sorted((out / "venv" / "lib").glob("python3*/site-packages/nvidia/cu*/bin"))
    path = [str(out / "venv" / "bin"), *map(str, tools), os.environ["PATH"]]
    return keep | dict(
        PATH=":".join(path), CHIP="nvidia", FLA_FLASH_QLA="0", HF_HUB_OFFLINE="1", LANG="C.UTF-8"
    )


def steps(out):
    """(file, kind, words, folder, minutes) of everything, in order. Each start goes once through all races
    before the next one begins, so a short run has a bit of each."""
    for name, folder, words, minutes in TESTS:
        yield out / f"test-{name}.json", "test", ["pytest", "-q", *words.split()], folder, minutes
    for start in range(1, STARTS + 1):
        for race, (folder, words, option, sizes, _, _, minutes) in RACES.items():
            for size in sizes:
                file = out / f"{race}-{start}-{re.sub('[^a-z0-9]+', '-', size.lower())}.json"
                yield file, race, [*words.split(), option, size], folder, minutes


def do(step, out):
    file, kind, words, folder, _ = step
    log, part = file.with_suffix(".log"), file.with_suffix(".part")
    command = [python(out), "-W", "ignore", "-m", *words]
    if kind != "test":
        wait_until_quiet()
        command += ["--output", part]
    before, began = smi("clocks.sm,clocks.mem,temperature.gpu,power.draw"), time.time()
    with open(log, "w") as said:
        try:
            code = subprocess.run(
                command,
                cwd=ROOT / folder,
                env=environment(out),
                stdout=said,
                stderr=subprocess.STDOUT,
                timeout=1800,
            ).returncode
        except subprocess.TimeoutExpired:
            code = "more than 30 minutes"
    result = json.loads(part.read_text()) if part.exists() and code == 0 else {}
    part.unlink(missing_ok=True)
    about = dict(kind=kind, passed=code == 0, code=code, minutes=(time.time() - began) / 60)
    about |= dict(before=before, after=smi("clocks.sm,clocks.mem,temperature.gpu,power.draw"))
    half = file.with_suffix(".half")
    half.write_text(json.dumps(about | dict(result=result), indent=1))
    half.replace(file)
    return about


def medians(result):
    """{size: {kernel: median}} of one file."""
    found = {}
    for x in result["results"]:
        size = f"{x['scenario']}, {x['rows']} rows" if "scenario" in x else x["case"]
        values = x.get("milliseconds") or x["microseconds"]
        found[size] = {name: median(v) for name, v in values.items()}
    return found


def summary(out):
    """What came out. The fastest rival counts at each size, and a start counts once all its sizes are there."""
    lines, lost = [], []
    for file, kind, *_ in steps(out):
        if file.exists() and not json.loads(file.read_text())["passed"]:
            lost.append(file.name)
    for race, (_, _, _, sizes, ours, rivals, _) in RACES.items():
        starts = {}
        for file, kind, *_ in steps(out):
            if kind == race and file.exists() and (x := json.loads(file.read_text()))["passed"]:
                starts.setdefault(int(file.name[len(race) + 1]), []).append(medians(x["result"]))
        whole = [
            dict(y for x in s for y in x.items()) for s in starts.values() if len(s) == len(sizes)
        ]
        lines.append(f"\n{race}: {len(whole)} whole starts of {STARTS}")
        if not whole:
            continue

        def average(start, fast, slow):
            ratios = [min(x[o] for o in slow) / x[fast] for x in start.values()]
            return prod(ratios) ** (1 / len(ratios))

        for what, fast, slow in [
            (" and ".join(rivals), ours, rivals),
            ("an exact copy", ours, [f"{ours}:again"]),
        ]:
            a = [average(s, fast, slow) for s in whole]
            lines.append(
                f"  {ours} against {what}: {median(a):.3f}x ({min(a):.3f} to {max(a):.3f})"
            )
        for size in whole[0]:
            r = [min(s[size][o] for o in rivals) / s[size][ours] for s in whole]
            lines.append(f"    {size:42} {median(r):.2f}x ({min(r):.2f} to {max(r):.2f})")
    if lost:
        lines.append("\nFailed: " + ", ".join(lost))
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--hours", type=float, required=True, help="it starts nothing that won't fit"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu", default="", help="stop if the GPU's name doesn't have this in it")
    args = parser.parse_args()
    end, out = time.time() + args.hours * 3600, args.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    machine(out, args.gpu)
    install(out)
    todo = [s for s in steps(out) if not s[0].exists()]
    say(
        f"{len(todo)} steps to do, about {sum(s[4] for s in todo) / 60:.1f} hours if this GPU is like ours"
    )
    took, skipped, bad = {}, 0, set()
    for file in out.glob("test-*.json"):
        if not json.loads(file.read_text())["passed"]:
            bad.add(next(t[1] for t in TESTS if file.name == f"test-{t[0]}.json"))
    for step in todo:
        file, kind, _, folder, minutes = step
        if kind != "test" and folder in bad:
            continue  # a wrong kernel has no speed
        expected = median(took[kind]) if kind in took else minutes
        if time.time() + expected * 60 * 1.3 > end:
            skipped += 1
            continue
        with attempt.alone():  # one at a time, if other programs here use the same lock
            about = do(step, out)
        took.setdefault(kind, []).append(about["minutes"])
        say(
            f"{file.stem}: {'done' if about['passed'] else 'FAILED'}, {about['minutes']:.1f} min of {expected:.1f} expected"
        )
        if kind == "test" and not about["passed"]:
            bad.add(folder)
    summary(out)
    if bad:
        print("Not timed, because a test failed: " + ", ".join(sorted(bad)))
    if skipped:
        print(
            f"{skipped} steps didn't fit into {args.hours} hours. The same command goes on with them."
        )


if __name__ == "__main__":
    main()
