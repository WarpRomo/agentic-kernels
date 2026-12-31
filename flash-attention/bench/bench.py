"""Race the kernels on identical inputs.

The kernels take turns, in a new random order each round, so heat and clock changes hit all
of them alike. Each timing repeats the call until it adds up to a few milliseconds.
Everything runs once untimed first: warm-up, and a check against the 64-bit answer.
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
from pathlib import Path

import torch

from attention.build import ROOT, device_arch
from attention.implementations import IMPLEMENTATIONS, get
from attention.reference import errors, reference

CASES = {  # name: (batch, heads, length, D, causal)
    f"{length} x{d}{' causal' if causal else ''}": (1, 4096 // d, length, d, causal)
    for d in (64, 128)
    for causal in (False, True)
    for length in (512, 1024, 2048, 4096, 8192)
}


def smi(fields):
    if not shutil.which("nvidia-smi"):
        return "nvidia-smi not found"
    query = ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader"]
    return subprocess.run(query, capture_output=True, text=True).stdout.strip()


def timed(function, inputs, causal, calls):
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(calls):
        function(*inputs, causal)
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / calls


def git_state(root):
    git = ["git", "-C", str(root)]
    commit = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True)
    status = [*git, "status", "--porcelain", "--", "."]
    changes = subprocess.run(status, capture_output=True, text=True)
    return {
        "commit": commit.stdout.strip() or None,
        "uncommitted_changes": bool(changes.stdout.strip()),
    }


def environment():
    return {
        "gpu": torch.cuda.get_device_name(0),
        "arch": device_arch(),
        "driver": smi("driver_version"),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "python": platform.python_version(),
        "system": platform.platform(),
        **git_state(ROOT),
        "command": " ".join(["python", "-m", "bench.bench", *sys.argv[1:]]),
        "time": time.strftime("%Y-%m-%d %H:%M:%S %z"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    fast = [name for name in IMPLEMENTATIONS if name != "naive"]
    parser.add_argument("--impl", nargs="+", default=fast)
    parser.add_argument("--case", nargs="+", default=list(CASES))
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    parser.add_argument(
        "--rising",
        action="store_true",
        help="scores that grow along the sequence: the worst case for guessing the maximum",
    )
    parser.add_argument("--milliseconds", type=float, default=4, help="per timing, at least")
    parser.add_argument("--no-check", action="store_true", help="skip the correctness check")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    # "v1 v1:again" times one kernel twice, which shows how small a gap is real.
    functions = {name: get(name) for name in args.impl}
    info = environment()
    print(json.dumps(info, indent=1))
    print(f"{'milliseconds':18}" + "".join(f"{name:>24}" for name in functions))
    results = []
    order = random.Random()
    for case in args.case:
        batch, heads, length, d, causal = CASES[case]
        torch.manual_seed(0)
        shape = (batch, heads, length, d)
        inputs = [
            torch.randn(shape, device="cuda").to(getattr(torch, args.dtype)) for _ in range(3)
        ]
        if args.rising:
            ramp = torch.linspace(-6, 6, length, device="cuda")[:, None]
            inputs[0] = inputs[0] * 0.1 + 1
            inputs[1] = (inputs[1] * 0.1 + ramp).to(inputs[1].dtype)
        accuracy = {}
        if not args.no_check:
            part = [x[:, :2] for x in inputs]
            exact = reference(*part, causal)
            for name, function in functions.items():
                accuracy[name] = errors(function(*inputs, causal)[:, :2], exact)
                assert os.environ.get("ANY_ANSWER") or accuracy[name][0] < 0.02, (
                    f"{name} is wrong: {accuracy[name]}"
                )
            del exact
            torch.cuda.empty_cache()
        calls = {}
        for name, function in functions.items():
            timed(function, inputs, causal, 1)
            once = timed(function, inputs, causal, 2)
            calls[name] = max(1, round(args.milliseconds / once))
        times = {name: [] for name in functions}
        sensors = []
        for round_ in range(args.rounds + 3):
            names = list(functions)
            order.shuffle(names)
            for name in names:
                value = timed(functions[name], inputs, causal, calls[name])
                if round_ >= 3:
                    times[name].append(value)
            if round_ in (3, args.rounds + 2):
                sensors.append(smi("clocks.sm,clocks.mem,temperature.gpu,power.draw"))
        line = f"{case:18}"
        for values in times.values():
            low, mid, high = torch.tensor(values).quantile(torch.tensor([0.25, 0.5, 0.75])).tolist()
            line += f"{f'{mid:.3f} ({low:.3f}-{high:.3f})':>24}"
        print(line, flush=True)
        results.append(
            dict(case=case, shape=shape, causal=causal, milliseconds=times, errors=accuracy)
        )
        results[-1]["clock_memory_temperature_power"] = sensors
    print("Median, with the middle half of the rounds in brackets.")
    if args.output:
        args.output.write_text(json.dumps(dict(environment=info, results=results), indent=1))


if __name__ == "__main__":
    main()
