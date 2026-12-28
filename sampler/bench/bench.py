"""Time the kernels on identical inputs, called the identical way.

Before every timed call, and outside the timer: restore the input (the kernels overwrite
it), then write 1 GiB so that no cache still holds it. That is vLLM's own method. The
kernels take turns within each repeat, so slow drift (heat, other programs) hits all of
them alike. Before timing, each kernel's output is checked against the 64-bit reference
(the first 256 rows, to fit in a laptop's memory).
"""

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import torch

from agent_kernels.build import ROOT, device_arch
from agent_kernels.implementations import get
from agent_kernels.inputs import make_logits, make_param
from agent_kernels.reference import check

SCENARIOS = {  # name: (logits, k, p)
    "peaked top-p .95": ("peaked", None, 0.95),
    "peaked top-k 20 top-p .95": ("peaked", 20, 0.95),
    "zipf top-p .9": ("zipf", None, 0.9),
    "zipf top-k 50": ("zipf", 50, None),
}
SLOW = {  # inputs that force v1 and v2 into their slow path
    "all equal, top-k 20": ("zeros", 20, None),
    "forced token, top-p .95": ("huge", None, 0.95),
}


def time_case(functions, source, k, p, repeats, warmups):
    """Microseconds per call, as {name: [one per repeat]}."""
    fresh = torch.empty_like(source)
    flush = torch.empty(1 << 30, dtype=torch.int8, device="cuda")
    events = {name: [] for name in functions}
    names = list(functions)
    for repeat in range(warmups + repeats):
        turn = repeat % len(names)
        for name in names[turn:] + names[:turn]:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            fresh.copy_(source)
            flush.zero_()
            start.record()
            functions[name](fresh, k, p)
            end.record()
            events[name].append((start, end))
        torch.cuda.synchronize()
    return {
        name: [1000 * a.elapsed_time(b) for a, b in pairs[warmups:]]
        for name, pairs in events.items()
    }


def quantile(values, q):
    return torch.tensor(values, dtype=torch.float64).quantile(q).item()


def environment():
    import triton

    props = torch.cuda.get_device_properties(0)
    git = ["git", "-C", str(ROOT)]
    commit = subprocess.run(
        [*git, "rev-parse", "-q", "--verify", "HEAD"], capture_output=True, text=True
    )
    changes = subprocess.run(
        [*git, "status", "--porcelain"], capture_output=True, text=True
    )
    return {
        "gpu": props.name,
        "arch": device_arch(),
        "compute_units": props.multi_processor_count,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "hip": torch.version.hip,
        "triton": triton.__version__,
        "python": platform.python_version(),
        "commit": commit.stdout.strip() or None,
        "uncommitted_changes": bool(changes.stdout.strip()),
        "command": " ".join(["python", "-m", "bench.bench", *sys.argv[1:]]),
        "time": time.strftime("%Y-%m-%d %H:%M:%S %z"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--impl", nargs="+", default=["vllm", "v2"])
    parser.add_argument("--rows", nargs="+", type=int, default=[1, 8, 64, 256])
    parser.add_argument("--vocab", nargs="+", type=int, default=[154880])
    parser.add_argument("--scenario", nargs="+", default=list(SCENARIOS))
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    # "vllm vllm:again" times one kernel twice, which shows how small a gap is real.
    functions = {name: get(name) for name in args.impl}
    info = environment()
    print(json.dumps(info, indent=1))
    header = f"{'scenario':28}{'vocab':>8}{'rows':>6}"
    print(header + "".join(f"{name + ' us':>22}" for name in functions))
    results = []
    for scenario in args.scenario:
        kind, k, p = {**SCENARIOS, **SLOW}[scenario]
        for vocab in args.vocab:
            for rows in args.rows:
                source = make_logits(kind, rows, vocab)
                ks = make_param(k, rows, torch.int32)
                ps = make_param(p, rows, torch.float32)
                part = slice(0, 256)
                kept = 0
                for function in functions.values():
                    output = function(source.clone(), ks, ps)[part]
                    checked = [None if t is None else t[part] for t in (ks, ps)]
                    check(source[part], output, *checked)
                    kept = output.isfinite().sum(1).median().item()
                    del output
                torch.cuda.empty_cache()
                times = time_case(functions, source, ks, ps, args.repeats, args.warmups)
                line = f"{scenario:28}{vocab:>8}{rows:>6}"
                for values in times.values():
                    low, mid, high = (quantile(values, q) for q in (0.25, 0.5, 0.75))
                    line += f"{f'{mid:.0f} ({low:.0f}-{high:.0f})':>22}"
                print(line, flush=True)
                results.append(
                    dict(
                        scenario=scenario,
                        vocab=vocab,
                        rows=rows,
                        median_tokens_kept=kept,
                        microseconds=times,
                    )
                )
    print("Median, with the middle half of the repeats in brackets.")
    if args.output:
        args.output.write_text(json.dumps(dict(environment=info, results=results)))


if __name__ == "__main__":
    main()
