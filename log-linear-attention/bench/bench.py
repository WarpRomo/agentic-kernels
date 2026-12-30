"""Race the kernels on identical inputs, on the chip that CHIP names.

The kernels take turns, in a new random order each round, so heat and clock changes hit all of them
alike. Everything runs untimed first: warm-up, and a check against the 64-bit answer.
"""

import argparse
import json
import platform
import random
import sys
import time
from pathlib import Path

import torch

from lla.implementations import CHIP, DEVICE, IMPLEMENTATIONS, THREADS, get
from lla.inputs import make
from lla.reference import error, reference

CASES = {
    f"{heads} heads, {tokens} tokens": (heads, tokens)
    for heads, tokens in [
        *[(16, 1024), (64, 1024), (16, 4096), (4, 8192)],  # practice, see task.toml
        *[(16, 2048), (24, 1536), (40, 700), (8, 6000)],  # new sizes for the final race
    ]
}


def milliseconds(run, inputs, least=4):
    """The time of one call. On a GPU, enough calls after each other to last `least` ms."""
    if CHIP == "cpu":
        run(*inputs)
        return run.seconds * 1e3

    def several(calls):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        for _ in range(calls):
            run(*inputs)
        end.record()
        end.synchronize()
        return start.elapsed_time(end) / calls

    if inputs[0].shape not in run.calls:
        several(1)
        run.calls[inputs[0].shape] = max(1, round(least / several(1)))
    return several(run.calls[inputs[0].shape])


def about():
    if CHIP == "cpu":
        names = [x for x in open("/proc/cpuinfo", encoding="utf-8") if x.startswith("model name")]
        chip = dict(chip=names[0].partition(":")[2].strip(), threads=THREADS)
    else:
        chip = dict(chip=torch.cuda.get_device_name(0), cuda=torch.version.cuda)
    return chip | {
        "torch": torch.__version__,
        "system": platform.platform(),
        "command": " ".join(["python", *sys.argv]),
        "time": time.strftime("%Y-%m-%d %H:%M:%S %z"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--impl", nargs="+", default=list(IMPLEMENTATIONS))
    parser.add_argument("--case", nargs="+", default=list(CASES))
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(THREADS)
    print(json.dumps(about(), indent=1))
    functions = {name: get(name) for name in args.impl}
    for function in functions.values():
        function.calls = {}
    results, order = [], random.Random(0)
    for case in args.case:
        heads, tokens = CASES[case]
        inputs = make(heads, tokens, device=DEVICE)
        exact, wrong = reference(*(x[:2] for x in inputs)), {}
        for name, function in functions.items():
            wrong[name] = error(function(*inputs)[:2], exact)
            assert wrong[name] < 0.003, f"{name} is wrong at {case}: {wrong[name]}"
        times = {name: [] for name in functions}
        for round_ in range(args.rounds + 1):
            names = list(functions)
            order.shuffle(names)
            for name in names:
                value = milliseconds(functions[name], inputs)
                if round_:
                    times[name].append(value)
        print(case)
        for name, values in times.items():
            low, mid, high = torch.tensor(values).quantile(torch.tensor([0.25, 0.5, 0.75])).tolist()
            print(f"  {Path(name).name:20} {mid:9.3f} ms ({low:.3f} to {high:.3f})", flush=True)
        results.append(dict(case=case, shape=[heads, tokens, 64], milliseconds=times, errors=wrong))
    if args.output:
        found = dict(environment=about(), results=results)
        args.output.write_text(json.dumps(found, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
