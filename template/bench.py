"""Race kernels on the same input. They take turns, in a new random order each round."""

import argparse
import json
import os
import random
from pathlib import Path
from statistics import median

from job.reference import error, make
from job.run import Kernel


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
    """Which kernels take turns with each other: {name: ms of one call} -> lists of names. Those
    over `apart` times slower than the fastest go first, among themselves. Between fast ones they would
    let the other cores sleep, and that shows in the next turn, however long it is."""
    fast = [name for name in once if once[name] <= apart * min(once.values())]
    return [group for group in ([n for n in once if n not in fast], fast) if group]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--impl", nargs="+", required=True)
    parser.add_argument("--case", nargs="+", required=True, help='for example "500 x 500"')
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    kernels, results = {name: Kernel(name) for name in args.impl}, []
    for case in args.case:
        inputs = make(*map(int, case.split(" x ")))

        def milliseconds(name, inputs=inputs):
            kernels[name](*inputs)
            return kernels[name].seconds * 1e3

        for name, kernel in kernels.items():
            assert os.environ.get("ANY_ANSWER") or error(kernel(*inputs), *inputs) < 2e-6, (
                f"{name} is wrong at {case}"
            )
        times = {name: [] for name in kernels}
        for names in groups({n: turn(lambda n=n: milliseconds(n)) for n in kernels}):
            for _ in range(args.rounds):
                for name in random.sample(names, len(names)):
                    times[name].append(turn(lambda n=name: milliseconds(n)))
        print(case, {Path(n).name: f"{median(t):.3f} ms" for n, t in times.items()})
        results.append(dict(case=case, milliseconds=times))
    # the loop reads this: for each case, every kernel's time in each round, by its --impl name
    args.output.write_text(json.dumps(dict(results=results)), encoding="utf-8")


if __name__ == "__main__":
    main()
