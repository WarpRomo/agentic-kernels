"""The race itself, for chips where each run reports its own time (Intel GPUs and CPUs).

Versions take turns in a new random order each round, after a warm-up, and every answer is checked
against the 64-bit one before it is timed.
"""

import argparse
import json
import os
import platform
import random
import sys
import time
from pathlib import Path
from statistics import median

import torch

from attention.build import ROOT
from attention.implementations import TYPES
from attention.reference import errors, reference
from bench.bench import CASES, git_state


def size(case):
    """A case from bench.py, or any other length written the same way, like "1001 x64 causal"."""
    if case in CASES:
        return CASES[case]
    length, d, *causal = case.split()
    return 1, 4096 // int(d[1:]), int(length), int(d[1:]), causal == ["causal"]


def turn(once, rest=20, least=50):
    """One kernel's turn: calls that add up to `least` milliseconds. What runs in the first `rest`
    milliseconds doesn't count, because cores that slept while another kernel ran need time to wake
    up. A kernel slower than all that runs once."""
    times, spent = [], 0
    while spent < rest + least or not times:
        value = once()
        if spent >= rest or value >= rest + least:
            times.append(value)
        spent += value
    return median(times)


def groups(once, apart=10):
    """Which kernels take turns with each other: {name: ms of one call} -> lists of names. Those over
    `apart` times slower than the fastest go first, among themselves. Between fast ones they would
    let the other cores sleep for a second, and that shows in the next turn, however long it is."""
    fast = [name for name in once if once[name] <= apart * min(once.values())]
    return [group for group in ([n for n in once if n not in fast], fast) if group]


def race(make, about, default, description):
    """make(name, inputs, causal) returns two functions: one runs once and says how many
    milliseconds it took, the other gives the answer."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--impl", nargs="+", default=default)
    parser.add_argument("--case", nargs="+", default=[c for c in CASES if CASES[c][2] <= 4096])
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    info = {
        **about,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "system": platform.platform(),
        **git_state(ROOT),
        "command": " ".join(["python", *sys.argv]),
        "time": time.strftime("%Y-%m-%d %H:%M:%S %z"),
    }
    print(json.dumps(info, indent=1))
    print(f"{'milliseconds':18}" + "".join(f"{name:>26}" for name in args.impl))
    results, order = [], random.Random()
    for case in args.case:
        batch, heads, length, d, causal = size(case)
        torch.manual_seed(0)
        shape = (batch, heads, length, d)
        inputs = [torch.randn(shape).to(next(iter(TYPES.values()))) for _ in range(3)]
        exact = reference(*(x[:, :1] for x in inputs), causal)
        runs, accuracy = {}, {}
        for name in args.impl:
            runs[name], answer = make(name, inputs, causal)
            accuracy[name] = errors(answer()[:, :1], exact)
            assert os.environ.get("ANY_ANSWER") or accuracy[name][0] < 0.02, (
                f"{name} is wrong: {accuracy[name]}"
            )
        times = {name: [] for name in args.impl}
        for names in groups({name: turn(runs[name]) for name in args.impl}):
            for round_ in range(args.rounds + 2):
                if not os.environ.get("FIXED_ORDER"):  # only to show what a random order is for
                    order.shuffle(names)
                for name in names:
                    value = turn(runs[name])
                    if round_ >= 2:
                        times[name].append(value)
        line = f"{case:18}"
        for values in times.values():
            low, mid, high = torch.tensor(values).quantile(torch.tensor([0.25, 0.5, 0.75])).tolist()
            line += f"{f'{mid:.2f} ({low:.2f}-{high:.2f})':>26}"
        print(line, flush=True)
        results.append(
            dict(case=case, shape=shape, causal=causal, milliseconds=times, errors=accuracy)
        )
    print("Median, with the middle half of the rounds in brackets.")
    if args.output:
        args.output.write_text(json.dumps(dict(environment=info, results=results), indent=1))
