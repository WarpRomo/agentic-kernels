"""Race the kernels the way a PyTorch program meets them: the whole call, timed from Python.

The clock starts before the call and stops when the GPU has finished. So the work that Python does
for each launch counts, which bench.bench leaves out on purpose.

With --model the inputs are like those in Qwen3-Next: q and k aren't scaled to length 1 yet, and
there are 16 heads of them, which 32 heads of v share two by two. Each function gets them as they are.
"""

import argparse
import json
import random
import time
from pathlib import Path

import torch

from bench.bench import CASES, environment
from gdn.implementations import get
from gdn.inputs import make
from gdn.reference import worst


def once(function, inputs, more):
    torch.cuda.synchronize()
    begin = time.perf_counter()
    function(*inputs, **more)
    torch.cuda.synchronize()
    return (time.perf_counter() - begin) * 1e3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--impl", nargs="+", default=["fla", "flashqla", "package"])
    parser.add_argument("--case", nargs="+", default=list(CASES))
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--model", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    functions, order = {name: get(name) for name in args.impl}, random.Random()
    info, results = environment(), []
    print(json.dumps(info, indent=1))
    print(f"{'milliseconds':28}" + "".join(f"{name:>24}" for name in functions))
    for case in args.case:
        q, k, v, gate, beta = make(*CASES[case])
        more = {}
        if args.model:
            q, k = (x[:, :, :16] * 3 for x in (q, k))
            q, k, more = q.contiguous(), k.contiguous(), {"use_qk_l2norm_in_kernel": True}
        inputs = q, k, v, gate, beta
        # One answer at a time, and then all spare memory goes back. A GPU that is out of memory moves some of it
        # to the computer's, and whatever lies there is slow from then on.
        first, apart = None, {}
        for name, function in functions.items():
            answer = function(*inputs, **more)[0]
            first = answer.cpu() if first is None else first
            apart[name] = worst(answer, first)
            del answer
            torch.cuda.empty_cache()
        assert max(apart.values()) < 0.012, f"the answers differ: {apart}"
        del first
        times = {name: [] for name in functions}
        for round_ in range(args.rounds + 3):
            names = list(functions)
            order.shuffle(names)
            for name in names:
                once(functions[name], inputs, more)  # wakes the GPU up again after the last kernel
                value = once(functions[name], inputs, more)
                if round_ >= 3:
                    times[name].append(value)
        line = f"{case:28}"
        for values in times.values():
            low, mid, high = torch.tensor(values).quantile(torch.tensor([0.25, 0.5, 0.75])).tolist()
            line += f"{f'{mid:.3f} ({low:.3f}-{high:.3f})':>24}"
        print(line, flush=True)
        results.append(dict(case=case, milliseconds=times, apart_from_the_first=apart))
    print("Median, with the middle half of the rounds in brackets.")
    if args.output:
        args.output.write_text(
            json.dumps(dict(environment=info, model=args.model, results=results), indent=1)
        )


if __name__ == "__main__":
    with torch.inference_mode():
        main()
