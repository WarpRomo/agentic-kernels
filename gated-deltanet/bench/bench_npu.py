"""Race kernels on Intel's NPU, also against OpenVINO: openvino:<plain|blocks>:<tokens per piece>:<DRIVER|PLUGIN>.

They take turns in a new random order every round, on the same inputs. A time runs from arrays in Windows' memory
to arrays in Windows' memory, so copies count for everyone. Every answer is checked before anything is timed.
"""

import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from gdn.graph import Graph
from gdn.inputs import make
from gdn.npu import NEEDS_SOMEONE, Kernel, note
from gdn.reference import error, reference

CASES = {
    f"1x {t} tokens, {h} heads": (1, t, h)
    for t, h in [
        (128, 4),
        (1024, 4),
        (1024, 16),
        (4096, 4),
        (512, 32),
        (256, 8),
        (2048, 12),
        (384, 1),
    ]
}
LIMIT = 0.006


class OpenVINO:
    def __init__(self, name):
        _, version, self.piece, compiler = name.split(":")
        here = Path(__file__).parent / "npu" / "openvino_server.py"
        path = subprocess.run(
            ["wslpath", "-w", str(here)], capture_output=True, text=True, check=True
        ).stdout.strip()
        words = [os.environ["OPENVINO_PYTHON"], path, version, self.piece, compiler]
        self.process = subprocess.Popen(words, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        assert json.loads(self.process.stdout.readline())["ok"]

    def ask(self, repeats):
        heads, tokens = self.shape
        self.process.stdin.write(
            json.dumps(dict(heads=heads, tokens=tokens, repeats=repeats)).encode()
            + b"\n"
            + self.blob
        )
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("OpenVINO's process ended")
        said = json.loads(line)
        whole = np.frombuffer(
            self.process.stdout.read(2 * heads * tokens * 128), np.float16
        ).reshape(heads, tokens, 128)
        last = np.frombuffer(self.process.stdout.read(2 * heads * 128 * 128), np.float16).reshape(
            heads, 128, 128
        )
        return whole, last, said

    def __call__(self, q, k, v, gate, beta, state=None):
        turn = lambda x: x[0].transpose(0, 1).float().half().numpy()  # noqa: E731
        self.shape = v.shape[2], v.shape[1]
        parts = [turn(x) for x in (q, k, v)] + [turn(x)[..., None] for x in (gate, beta)]
        self.blob = b"".join(
            np.ascontiguousarray(x).tobytes() for x in [*parts, state[0].half().numpy()]
        )
        whole, last, _ = self.ask(1)
        return torch.from_numpy(whole.astype(np.float32)).transpose(0, 1)[None], torch.from_numpy(
            last.astype(np.float32)
        )[None]

    def again(self, repeats=1):
        said = self.ask(repeats)[2]
        return said["milliseconds"], said["npu"]

    def close(self):
        self.process.stdin.close(), self.process.wait(30)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--impl", nargs="+", required=True)
    parser.add_argument("--case", nargs="+", default=list(CASES))
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    runs, results, order = {}, [], random.Random()
    for name in args.impl:
        runs[name] = (
            OpenVINO(name)
            if name.startswith("openvino")
            else (Graph if ".py" in name else Kernel)(name.partition("@")[0])
        )
    for case in args.case:
        batch, tokens, heads = CASES[case]
        inputs = make(batch, tokens, heads)
        state = torch.randn(batch, heads, 128, 128)
        exact, last = reference(*inputs, state)
        wrong, racing = {}, []
        for name, run in runs.items():
            out, final = run(*inputs, state)
            wrong[name] = max(error(out, exact), error(final, last))
            if wrong[name] < LIMIT or os.environ.get("ANY_ANSWER"):
                racing.append(name)
            elif not name.startswith("openvino"):
                raise SystemExit(f"{name} is wrong at {case}: {wrong[name]}")
        times, inside = {n: [] for n in racing}, {n: [] for n in racing}
        for round_ in range(args.rounds + 1):
            names = list(racing)
            order.shuffle(names)
            for name in names:
                ms, npu = runs[name].again(2)
                if round_:
                    times[name].append(sum(ms) / 2), inside[name].append(sum(npu) / 2)
        print(case)
        for name in runs:
            if name in racing:
                low, mid, high = np.percentile(times[name], [25, 50, 75])
                print(
                    f"  {name.split('/')[-1]:32} {mid:9.3f} ms ({low:.3f} to {high:.3f}), launches {np.median(inside[name]):.3f}, error {wrong[name]:.1e}",
                    flush=True,
                )
            else:
                print(f"  {name:32} WRONG {wrong[name]:.1e}, not timed", flush=True)
        results.append(dict(case=case, milliseconds=times, launches=inside, errors=wrong))
    for run in runs.values():
        run.close()
    if args.output:
        about = dict(
            command=" ".join(["python", *sys.argv]), time=time.strftime("%Y-%m-%d %H:%M:%S %z")
        )
        args.output.write_text(json.dumps(dict(environment=about, results=results), indent=1))


if __name__ == "__main__":
    try:
        main()
    finally:
        if note().exists():
            print(note().read_text(encoding="utf-8"), flush=True)
            os._exit(NEEDS_SOMEONE)
