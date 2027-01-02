"""Race the kernels on identical inputs.

The kernels take turns, in a new random order each round, so heat and clock changes hit all
of them alike. Everything runs once untimed first: warm-up, and a check of the answer.

The public kernels are several launches from Python, and ours is one call. To time only the
GPU, a long dummy job goes first: while it runs, all the launches line up behind it.
"""

import argparse
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
from pathlib import Path

import torch

from gdn.build import ROOT, device_arch
from gdn.implementations import get
from gdn.inputs import make
from gdn.reference import error, reference, worst

CASES = {  # name: (batch, tokens, heads)
    f"{batch}x {tokens} tokens, {heads} heads": (batch, tokens, heads)
    for batch, tokens in ((1, 1024), (1, 4096), (1, 16384), (1, 32768), (4, 4096), (16, 1024))
    for heads in (16, 32)
}


def smi(fields):
    if not shutil.which("nvidia-smi"):
        return "nvidia-smi not found"
    query = ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader"]
    return subprocess.run(query, capture_output=True, text=True).stdout.strip()


def timed(function, inputs, calls, busy):
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for _ in range(4):
        busy @ busy
    start.record()
    for _ in range(calls):
        function(*inputs)
    late = start.query()  # the dummy job ended before the last launch was in line
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / calls, late


def git_state(root):
    git = ["git", "-C", str(root)]
    commit = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True)
    status = [*git, "status", "--porcelain", "--", "."]
    changes = subprocess.run(status, capture_output=True, text=True)
    return {
        "commit": commit.stdout.strip() or None,
        "uncommitted_changes": bool(changes.stdout.strip()),
    }


def installed(package):
    """Its version, or None. Tuning a kernel doesn't need the packages it's compared with here."""
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def environment():
    fla = find_spec("fla")
    return {
        "gpu": torch.cuda.get_device_name(0),
        "arch": device_arch(),
        "driver": smi("driver_version"),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "triton": installed("triton"),
        "tilelang": installed("tilelang"),
        "flash_qla": installed("flash-qla"),
        "fla_commit": fla and git_state(Path(fla.origin).parent.parent)["commit"],
        "python": platform.python_version(),
        "system": platform.platform(),
        **git_state(ROOT),
        "command": " ".join(["python", "-m", "bench.bench", *sys.argv[1:]]),
        "time": time.strftime("%Y-%m-%d %H:%M:%S %z"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--impl", nargs="+", default=["fla", "flashqla", "v5", "v6"])
    parser.add_argument("--case", nargs="+", default=list(CASES))
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--keep", type=float, default=8, help="how slowly memory fades")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    # "v1 v1:again" times one kernel twice, which shows how small a gap is real.
    functions = {name: get(name) for name in args.impl}
    busy = torch.randn(4096, 4096, device="cuda")
    info = environment()
    print(json.dumps(info, indent=1))
    print(f"{'milliseconds':28}" + "".join(f"{name:>24}" for name in functions))
    results = []
    order = random.Random()
    for case in args.case:
        batch, tokens, heads = CASES[case]
        inputs = make(batch, tokens, heads, args.keep)
        part = [x[:1, :1024] for x in inputs]
        exact = reference(*part)[0]
        # The exact version is too slow for all of it. So it checks the start of the first text, and the rest
        # and the final state are compared with the first kernel in the race.
        accuracy, apart, first = {}, {}, None
        for name, function in functions.items():
            answer = function(*inputs)
            accuracy[name] = error(answer[0][:1, :1024], exact)
            first = first or [x.cpu() for x in answer]
            apart[name] = [worst(x, y) for x, y in zip(answer, first)]
            del answer
            torch.cuda.empty_cache()
            assert os.environ.get("ANY_ANSWER") or (
                accuracy[name] < 0.006 and max(apart[name]) < 0.012
            ), f"{name} is wrong: {accuracy[name]}, and from the first kernel {apart[name]}"
        del first
        waits = 0
        times = {name: [] for name in functions}
        sensors = []
        for round_ in range(args.rounds + 3):
            names = list(functions)
            order.shuffle(names)
            for name in names:
                value, late = timed(functions[name], inputs, 2, busy)
                if round_ >= 3:
                    times[name].append(value)
                    waits += late
            if round_ in (3, args.rounds + 2):
                sensors.append(smi("clocks.sm,clocks.mem,temperature.gpu,power.draw"))
        line = f"{case:28}"
        for values in times.values():
            low, mid, high = torch.tensor(values).quantile(torch.tensor([0.25, 0.5, 0.75])).tolist()
            line += f"{f'{mid:.3f} ({low:.3f}-{high:.3f})':>24}"
        print(line, f"  late: {waits}" if waits else "", flush=True)
        results.append(dict(case=case, milliseconds=times, errors=accuracy, late_launches=waits))
        results[-1]["apart_from_the_first"] = apart  # output, final state
        results[-1]["clock_memory_temperature_power"] = sensors
    print("Median, with the middle half of the rounds in brackets.")
    if args.output:
        args.output.write_text(json.dumps(dict(environment=info, results=results), indent=1))


if __name__ == "__main__":
    main()
