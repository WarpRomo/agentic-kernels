"""The main speeds again, each in five fresh starts. What we compare and when we stop is written down in docs/CLAIMS.md.

python tools/headlines.py run intel-gpu [--starts 5]    time it. Starts that are already in its file aren't repeated
python tools/headlines.py table                         the table in docs/CLAIMS.md, from the files

Each race needs its own setup, see the project's README. Run it with the Python of that setup.
"""

import argparse
import json
import os
import shlex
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
    "intel-gpu-openvino": (  # up to 2,048 tokens, see bench_intel.py
        "flash-attention",
        {"CHIP": "intel"},
        [
            "bench.bench_intel --rounds 12 --impl v4 v4:again pytorch-onednn openvino --case "
            + " ".join(
                f"'{n} x{d}{mask}'"
                for d in (64, 128)
                for mask in ("", " causal")
                for n in (512, 1024, 2048)
            )
        ],
        [
            (
                "Flash Attention, Intel GPU, compared with PyTorch or OpenVINO, whichever is faster",
                "v4",
                ["pytorch-onednn", "openvino"],
            )
        ],
    ),
    "intel-gpu-v5": (  # v4 with more rows per thread, found by a sweep
        "flash-attention",
        {"CHIP": "intel"},
        ["bench.bench_intel --rounds 12 --impl v5 v5:again v4 v3 pytorch-onednn"],
        [
            ("Flash Attention, Intel GPU, v5 compared with PyTorch", "v5", ["pytorch-onednn"]),
            ("v5 compared with the best kernel by agents", "v5", ["v4", "v3"]),
        ],
    ),
    "intel-gpu-odd": (  # lengths that no tile divides
        "flash-attention",
        {"CHIP": "intel"},
        [
            "bench.bench_intel --rounds 12 --impl v4 v4:again pytorch-onednn openvino --case "
            + " ".join(
                f"'{n} x{d}{mask}'"
                for d in (64, 128)
                for mask in ("", " causal")
                for n in (499, 1001, 1999)
            )
        ],
        [
            (
                "The same at 499, 1,001 and 1,999 tokens",
                "v4",
                ["pytorch-onednn", "openvino"],
            )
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
    "npu": (
        "gated-deltanet",
        {},
        [
            "windows bench/npu/race_chips.py --case 128,4 256,8 384,1 512,32 1024,4 1024,16 2048,12 "
            "--run npu:ours npu:llamacpp@16 npu:llamacpp@64 npu:llamacpp@128 cpu:op cpu:ours "
            "cpu:llamacpp@128 gpu:op gpu:ours gpu:llamacpp@128"
        ],
        [
            (
                "Gated DeltaNet, Intel NPU, compared with llama.cpp's graph",
                "npu:ours",
                "npu:llamacpp@16 npu:llamacpp@64 npu:llamacpp@128".split(),
            ),
            (
                "The same, compared with the processor's CPU cores",
                "npu:ours",
                "cpu:op cpu:ours cpu:llamacpp@128".split(),
            ),
            (
                "The same, compared with the processor's built-in GPU",
                "npu:ours",
                "gpu:op gpu:ours gpu:llamacpp@128".split(),
            ),
        ],
    ),
    "npu-floor": (  # how much room is left, see bench/npu/floor.py
        "gated-deltanet",
        {},
        [
            "windows bench/npu/race_chips.py --case 128,4 256,8 384,1 512,32 1024,4 1024,16 2048,12 "
            "--run npu:floor@empty npu:floor@math npu:floor@half npu:ours cpu:op cpu:ours cpu:llamacpp@128"
        ],
        [],
    ),
    "npu-pytorch": (
        "gated-deltanet",
        {},
        [
            "windows bench/npu/race_chips.py --rounds 9 --case 128,4 256,8 384,1 512,32 1024,4 1024,16 2048,12 "
            "--run npu:pytorch npu:ours cpu:pytorch"
        ],
        [
            (
                "The same, called from PyTorch, compared with a plain PyTorch loop on the CPU",
                "npu:pytorch",
                ["cpu:pytorch"],
            ),
        ],
    ),
    "npu-energy": (
        "gated-deltanet",
        {},
        [
            "windows bench/npu/race_chips.py --rounds 5 --seconds 8 --turns 1 --case 1024,4 1024,16 "
            "--run npu:ours npu:llamacpp@64 cpu:op cpu:ours gpu:op gpu:ours"
        ],
        [],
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
                    python, out = [sys.executable, "-W", "ignore", "-m"], Path(spare) / "out.json"
                    if words.startswith(
                        "windows "
                    ):  # from WSL, the NPU is only on the Windows side
                        python, words = (
                            [os.environ["OPENVINO_PYTHON"]],
                            words.removeprefix("windows "),
                        )
                        out = Path("build") / f"{name}.json"
                        (ROOT / folder / "build").mkdir(exist_ok=True)
                    subprocess.run(
                        [*python, *shlex.split(words), "--output", str(out)],
                        cwd=ROOT / folder,
                        env=os.environ | env,
                        check=True,
                        stdout=subprocess.DEVNULL,
                    )
                    parts.append(json.loads((ROOT / folder / out).read_text()))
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
            if "scenario" in x:
                size = f"{x['scenario']}, {x['rows']} rows"
            else:
                size = x.get("case") or f"{x['tokens']} tokens, {x['heads']} heads"
            values = x.get("milliseconds") or x["microseconds"]
            found.setdefault(size, {}).update({n: median(v) for n, v in values.items()})
    return found


def compared(starts, ours, others, only=None):
    """How many times as fast ours is: the average of each start, and the median of each size."""
    sizes, averages = {}, []
    for start in map(times, starts):
        ratios = {
            size: min(x[o] for o in others if o in x) / x[ours]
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
    missing = []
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
            ours, others, *_ = who
            for size, x in times(starts[0]).items():
                if size in sizes and (lost := [o for o in others if o not in x]):
                    missing.append(f"{size}: {', '.join(lost)}. Ours there: {sizes[size]:.2f}x")
    if missing:
        print("\nRivals that didn't compile or run, so the best of the others counts:")
        print("\n".join(f"- {line}" for line in missing))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("what", choices=["run", "table"])
    parser.add_argument("race", nargs="?", choices=list(RACES))
    parser.add_argument("--starts", type=int, default=5)
    args = parser.parse_args()
    table() if args.what == "table" else run(args.race, args.starts)
