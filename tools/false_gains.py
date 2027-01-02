"""How often is the loop's judge wrong? It gets kernels whose real gain we know, as if an agent had handed them in.

python tools/false_gains.py run --out <folder> [--first]    time them. Tries that are already saved aren't repeated
python tools/false_gains.py table --out <folder>

    copy      an exact copy of the best kernel. Every gain is false. Today's rule, 100 times
    slow-1    the best so far is the same kernel, slowed by about 1%, and the original is handed in. 30 times.
    slow-2    Also with about 2% and 5%
    slow-5
    old       an exact copy under our first rule: one start, always in the same order, any gain wins. 100 times
    size-1    how much slower the slowed kernels really are: both in one race, in 10 fresh starts each
    size-2
    size-5

The order is random, with a fixed seed. --first does five of each kind, to see how long it takes. Those count too.
The tests are left out, because they don't decide which of two right kernels is faster. CPU only.
"""

import argparse
import json
import random
import sys
import time
from math import sqrt
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "loop"))
TIMES = {"copy": 100, "slow-1": 30, "slow-2": 30, "slow-5": 30, "old": 100}
TIMES |= {"size-1": 10, "size-2": 10, "size-5": 10}
SEED = 90127
SLOWER = """
#include <chrono>
// The same kernel, and then it waits for a fixed share of the time it took
extern "C" int attention(const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out,
                         int heads, int q_length, int kv_length, int d, int causal, int threads) {
    using clock = std::chrono::steady_clock;
    const auto begin = clock::now();
    const int code = attention_itself(q, k, v, out, heads, q_length, kv_length, d, causal, threads);
    const auto end = begin + std::chrono::duration_cast<clock::duration>((clock::now() - begin) * SHARE);
    while (clock::now() < end) {}
    return code;
}
"""


def order(first):
    """Every try as (kind, number). The five of each kind that go first are picked in the random order."""
    tries = [(kind, i) for kind, times in TIMES.items() for i in range(times)]
    random.Random(SEED).shuffle(tries)
    seen, early, late = {}, [], []
    for one in tries:
        seen[one[0]] = seen.get(one[0], 0) + 1
        (early if seen[one[0]] <= 5 else late).append(one)
    return early if first else early + late


def kernels(out):
    """The best kernel, a copy of it, and the slowed ones, each in a file of its own."""
    text = (ROOT / "flash-attention/kernels/cpu/v1_agents.cpp").read_text(encoding="utf-8")
    name = 'extern "C" int attention('
    assert text.count(name) == 1
    made = {"best": text, "copy": text, "again": text}
    for percent in (1, 2, 5):
        slow = text.replace(name, 'extern "C" int attention_itself(')
        made[f"slow-{percent}"] = slow + SLOWER.replace("SHARE", str(1 + percent / 100))
    folder = out / "kernels"
    folder.mkdir(parents=True, exist_ok=True)
    for key, code in made.items():
        file = folder / f"{key}.cpp"
        if not file.exists() or file.read_text(encoding="utf-8") != code:
            file.write_text(code, encoding="utf-8")
    return {key: (folder / f"{key}.cpp").resolve() for key in made}


def one(kind, task, project, files):
    import attempt

    best, copy, again = (files[x] for x in ("best", "copy", "again"))
    what, _, percent = kind.partition("-")
    if kind == "old":
        fixed = task | dict(env=task["env"] | {"FIXED_ORDER": "1"})
        times, said = attempt.time_kernels(fixed, project, [best, copy], task["cases"], 7)
        gains, off = [attempt.speedup(times, str(copy), str(best))[0]] if times else [], []
        won = bool(times) and gains[0] > 1
    elif what == "size":
        slow = files[f"slow-{percent}"]
        times, said = attempt.time_kernels(task, project, [slow, best], task["cases"], 7)
        gains, off, won = (
            [attempt.speedup(times, str(best), str(slow))[0]] if times else [],
            [],
            None,
        )
    else:
        old, new = (best, copy) if kind == "copy" else (files[kind], best)
        # The starting kernel is only there to say how far a run has come, so here it's the best one
        twin = again if kind == "copy" else out_of(files[kind])
        times, gains, off, said = attempt.compare(task, project, new, old, old, twin)
        won = bool(gains) and median(gains) > attempt.needed(off)
    return dict(gains=gains, copy_off=off, won=won, problem=said, milliseconds=times)


def out_of(file):
    """A second file with the same code, for the exact copy."""
    twin = file.with_name(f"{file.stem}-again{file.suffix}")
    twin.write_text(file.read_text(encoding="utf-8"), encoding="utf-8")
    return twin


def run(out, first):
    import attempt

    task, project = attempt.load_task("flash-attention", "cpu"), ROOT / "flash-attention"
    files, log = kernels(out), out / "tries.jsonl"
    done = [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
    done = {(x["kind"], x["number"]) for x in done}
    for kind, number in order(first):
        if (kind, number) in done:
            continue
        with attempt.alone():
            began = time.time()
            found = one(kind, task, project, files)
        record = dict(kind=kind, number=number, **found, seconds=round(time.time() - began, 1))
        with open(log, "a", encoding="utf-8") as file:
            file.write(json.dumps(record | dict(time=attempt.now())) + "\n")
        said = ", ".join(f"{x:.3f}" for x in found["gains"])
        print(
            f"{kind} {number}: {said} {'won' if found['won'] else ''} {record['seconds']} s",
            flush=True,
        )


def interval(hits, n, z=1.96):
    """Wilson's 95% interval for a share."""
    middle, half = hits + z * z / 2, z * sqrt(hits * (n - hits) / n + z * z / 4)
    return (middle - half) / (n + z * z), (middle + half) / (n + z * z)


def table(out):
    tries = [json.loads(x) for x in (out / "tries.jsonl").read_text().splitlines()]
    print(
        "| Kind | Tries | Became the new best | 95% interval | Measured gain, median | Lowest to highest |"
    )
    print("|---|---:|---:|---:|---:|---:|")
    for kind in TIMES:
        mine = [x for x in tries if x["kind"] == kind and x["gains"]]
        if not mine:
            continue
        gains, hits = sorted(median(x["gains"]) for x in mine), sum(bool(x["won"]) for x in mine)
        low, high = interval(hits, len(mine))
        won = (
            ("", "") if kind.startswith("size") else (hits, f"{100 * low:.0f} to {100 * high:.0f}%")
        )
        print(
            f"| {kind} | {len(mine)} | {won[0]} | {won[1]} | {median(gains):.3f}x | {gains[0]:.3f} to {gains[-1]:.3f}x |"
        )
    if bad := [x for x in tries if not x["gains"]]:
        print(f"\nFailed: {[(x['kind'], x['number'], x['problem'][-200:]) for x in bad]}")
    print(f"\n{sum(x['seconds'] for x in tries) / 3600:.1f} hours")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("what", choices=["run", "table"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--first", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    table(args.out) if args.what == "table" else run(args.out, args.first)
