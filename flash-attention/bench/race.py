"""The race itself, for chips where each run reports its own time (Intel GPUs and CPUs).

Versions take turns in a new random order each round, after a warm-up, and every answer is checked
against the 64-bit one before it is timed.
"""

import argparse
import json
import platform
import random
import sys
import time
from pathlib import Path

import torch

from attention.build import ROOT
from attention.reference import errors, reference
from bench.bench import CASES, git_state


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
    results, order = [], random.Random(0)
    for case in args.case:
        batch, heads, length, d, causal = CASES[case]
        torch.manual_seed(0)
        shape = (batch, heads, length, d)
        inputs = [torch.randn(shape).half() for _ in range(3)]
        exact = reference(*(x[:, :1] for x in inputs), causal)
        runs, accuracy = {}, {}
        for name in args.impl:
            runs[name], answer = make(name, inputs, causal)
            accuracy[name] = errors(answer()[:, :1], exact)
            assert accuracy[name][0] < 0.02, f"{name} is wrong: {accuracy[name]}"
        times = {name: [] for name in args.impl}
        for round_ in range(args.rounds + 2):
            names = list(args.impl)
            order.shuffle(names)
            for name in names:
                value = runs[name]()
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
