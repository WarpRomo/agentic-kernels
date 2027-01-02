"""The main speeds again, each in five fresh starts. What we compare and when we stop is written down in docs/CLAIMS.md.

python tools/headlines.py run intel-gpu [--starts 5]    time it. Starts that are already in its file aren't repeated
python tools/headlines.py table                         the table in docs/CLAIMS.md, from the files

Each race needs its own setup, see the project's README. Run it with the Python of that setup.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from math import prod
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "loop"))
FILES = ROOT / "docs" / "claims"
MANY, FEW = ["zipf top-p .9"], ["peaked top-p .95", "peaked top-k 20 top-p .95", "zipf top-k 50"]

# name: folder, environment, programs that run one after the other in each start, and what is compared:
# (what it says in the table, ours, the others, of which the fastest counts at each size)
RACES = {
    "nvidia": (
        "flash-attention",
        {"CHIP": "nvidia"},
        ["bench.bench --rounds 30 --impl v3 v3:again pytorch-flash pytorch-cudnn"],
        [
            (
                "Flash Attention, NVIDIA GPU, compared with PyTorch",
                "v3",
                ["pytorch-flash", "pytorch-cudnn"],
            )
        ],
    ),
    "intel-gpu": (
        "flash-attention",
        {"CHIP": "intel"},
        [
            "bench.bench_intel --rounds 12 --impl v4 v4:again pytorch-onednn package-model pytorch-call-model"
        ],
        [
            ("Flash Attention, Intel GPU, compared with PyTorch", "v4", ["pytorch-onednn"]),
            (
                "The same, called from PyTorch as in a model",
                "package-model",
                ["pytorch-call-model"],
            ),
        ],
    ),
    "cpu": (
        "flash-attention",
        {"CHIP": "cpu"},
        [
            "bench.bench_cpu --rounds 15 --impl v1 v1:again package-model",
            "bench.bench_cpu --rounds 15 --impl pytorch pytorch-fp16 pytorch-model pytorch-fp16-model",
        ],
        [
            ("Flash Attention, CPU, compared with PyTorch", "v1", ["pytorch", "pytorch-fp16"]),
            (
                "The same, called from PyTorch as in a model",
                "package-model",
                ["pytorch-model", "pytorch-fp16-model"],
            ),
        ],
    ),
    "gated-deltanet": (
        "gated-deltanet",
        {"CHIP": "nvidia"},
        ["bench.bench --rounds 30 --impl v6 v6:again v5 flashqla fla"],
        [
            ("Gated DeltaNet, NVIDIA GPU, compared with FlashQLA", "v6", ["flashqla"]),
            ("The same, compared with flash-linear-attention", "v6", ["fla"]),
        ],
    ),
    "gated-deltanet-pytorch": (
        "gated-deltanet",
        {"CHIP": "nvidia"},
        ["bench.bench_calls --rounds 25 --model --impl package package:again flashqla fla"],
        [
            (
                "Gated DeltaNet, called from PyTorch as in a model, compared with FlashQLA",
                "package",
                ["flashqla"],
            )
        ],
    ),
    "sampler": (
        "sampler",
        {"CHIP": "nvidia"},
        ["bench.bench --repeats 30 --impl v2 v2:again vllm"],
        [
            ("Sampler, many tokens kept, compared with vLLM", "v2", ["vllm"], MANY),
            ("Sampler, few tokens kept, compared with vLLM", "v2", ["vllm"], FEW),
        ],
    ),
}


def run(name, starts):
    import attempt
    import quiet

    folder, env, programs, _ = RACES[name]
    file = FILES / f"{name}.json"
    FILES.mkdir(exist_ok=True)
    done = json.loads(file.read_text()) if file.exists() else []
    while len(done) < starts:

        def once():
            parts = []
            for words in programs:
                with tempfile.TemporaryDirectory() as spare:
                    out = Path(spare) / "out.json"
                    words_ = [
                        sys.executable,
                        "-W",
                        "ignore",
                        "-m",
                        *words.split(),
                        "--output",
                        str(out),
                    ]
                    subprocess.run(
                        words_,
                        cwd=ROOT / folder,
                        env=os.environ | env,
                        check=True,
                        stdout=subprocess.DEVNULL,
                    )
                    parts.append(json.loads(out.read_text()))
            return parts

        with attempt.alone():
            parts = quiet.undisturbed(once, aside=attempt.aside)
        for part in parts:
            part["environment"]["command"] = None  # has a path of this computer
        done.append(parts)
        file.write_text(json.dumps(done) + "\n")
        print(f"{name}: start {len(done)} of {starts}", flush=True)


def times(start):
    """{size: {kernel: its median}} for one start."""
    found = {}
    for part in start:
        for x in part["results"]:
            size = x.get("case") or f"{x['scenario']}, {x['rows']} rows"
            values = x.get("milliseconds") or x["microseconds"]
            found.setdefault(size, {}).update({n: median(v) for n, v in values.items()})
    return found


def compared(starts, ours, others, only=None):
    """How many times as fast ours is: the average of each start, and the median of each size."""
    sizes, averages = {}, []
    for start in map(times, starts):
        ratios = {
            size: min(x[o] for o in others) / x[ours]
            for size, x in start.items()
            if not only or size.startswith(tuple(f"{o}," for o in only))
        }
        averages.append(prod(ratios.values()) ** (1 / len(ratios)))
        for size, ratio in ratios.items():
            sizes.setdefault(size, []).append(ratio)
    return averages, {size: median(x) for size, x in sizes.items()}


def table():
    print(
        "| What | Starts | Median | Lowest to highest start | Single sizes | Sizes where ours is slower |"
    )
    print("|---|---:|---:|---:|---:|---:|")
    for name, (*_, claims) in RACES.items():
        file = FILES / f"{name}.json"
        if not file.exists():
            continue
        starts = json.loads(file.read_text())
        for what, *who in claims:
            averages, sizes = compared(starts, *who)
            slower = sum(x < 1 for x in sizes.values())
            print(
                f"| {what} | {len(starts)} | **{median(averages):.2f}x** | {min(averages):.2f} to {max(averages):.2f}x "
                f"| {min(sizes.values()):.2f} to {max(sizes.values()):.2f}x | {slower} of {len(sizes)} |"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("what", choices=["run", "table"])
    parser.add_argument("race", nargs="?", choices=list(RACES))
    parser.add_argument("--starts", type=int, default=5)
    args = parser.parse_args()
    table() if args.what == "table" else run(args.race, args.starts)
