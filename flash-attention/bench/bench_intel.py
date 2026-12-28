"""Race the Intel kernels against PyTorch on an Intel GPU.

Same method as bench.py: random turns, warm-up first, everything checked against the 64-bit
answer. Times come from the GPU's own clock, without copies to or from the CPU. For our kernels
that includes packing K.
"""

import argparse
import json
import platform
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from attention import intel
from attention.build import ROOT
from attention.reference import errors, reference
from bench.bench import CASES, git_state

BACKENDS = {"naive": SDPBackend.MATH, "pytorch-onednn": SDPBackend.OVERRIDEABLE}


def ours(name, inputs, causal):
    base, _, option = name.partition(":")
    source = Path(base) if base.endswith(".cl") else next(intel.KERNELS.glob(f"{base}_*.cl"))
    kernel = intel.Kernel(source, int(option[2:]) if option.startswith("M=") else None)
    buffers = kernel.upload(*inputs)

    def run():
        _, (first, last) = kernel.launch(buffers, inputs[0].shape, inputs[1].shape[2], causal)
        last.wait()
        return (last.profile.end - first.profile.start) * 1e-6

    return run, lambda: kernel(*inputs, causal)


def pytorch(name, inputs, causal):
    inputs = [x.to("xpu") for x in inputs]

    def attention():
        with sdpa_kernel(BACKENDS[name]):
            return F.scaled_dot_product_attention(*inputs, is_causal=causal)

    def run():
        start, end = (torch.xpu.Event(enable_timing=True) for _ in range(2))
        start.record()
        attention()
        end.record()
        end.synchronize()
        return start.elapsed_time(end)

    return run, lambda: attention().cpu()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--impl", nargs="+", default=["naive", "pytorch-onednn", "v2"])
    parser.add_argument("--case", nargs="+", default=[c for c in CASES if CASES[c][2] <= 4096])
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    device = intel.find_device()
    info = {
        "gpu": device.name,
        "driver": device.driver_version,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "system": platform.platform(),
        **git_state(ROOT),
        "command": " ".join(["python", "-m", "bench.bench_intel", *sys.argv[1:]]),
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
            make = pytorch if name in BACKENDS else ours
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


if __name__ == "__main__":
    main()
