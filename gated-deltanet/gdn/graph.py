"""Gated DeltaNet on the NPU as an OpenVINO graph, called like every other implementation.
python -m gdn.graph <graph.py> [--report]    compile it, or see what a run spends its time on
python -m gdn.graph <graph.py> --why         its answers are wrong: is it the graph, or the compiler for the NPU?"""

import atexit
import json
import os
import subprocess
import threading
import sys
from pathlib import Path

import numpy as np
import torch

D = 128


def windows(path):
    words = ["wslpath", "-w", str(path)]
    return subprocess.run(words, capture_output=True, text=True, check=True).stdout.strip()


def server(source, *more):
    words = [os.environ["OPENVINO_PYTHON"], windows(Path(__file__).parent / "graph_server.py")]
    return [*words, windows(Path(source).resolve()), *more]


SECONDS = 600  # for one request. Compiling a graph for a new size can take minutes


class Graph:
    def __init__(self, source, device="NPU"):
        self.source, self.device, self.process = Path(source).resolve(), device, None

    def start(self):
        words = server(self.source, self.device)
        self.process = subprocess.Popen(words, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        atexit.register(self.close)
        if not self.process.stdout.readline():
            raise RuntimeError(f"{self.source.name} doesn't load, see above")

    def ask(self, repeats):
        if self.process is None:
            self.start()
        heads, tokens = self.shape
        job = json.dumps(dict(heads=heads, tokens=tokens, repeats=repeats)).encode()
        limit = threading.Timer(SECONDS, self.process.kill)
        limit.start()
        try:
            self.process.stdin.write(job + b"\n" + self.blob), self.process.stdin.flush()
            line = self.process.stdout.readline()
        finally:
            late = limit.finished.is_set()
            limit.cancel()
        if not line:
            raise RuntimeError(
                f"No answer after {SECONDS} seconds, so it was stopped"
                if late
                else "OpenVINO's process ended, see above"
            )

        def array(*shape):
            data = self.process.stdout.read(2 * int(np.prod(shape)))
            return torch.from_numpy(
                np.frombuffer(data, np.float16).astype(np.float32).reshape(shape)
            )

        return array(heads, tokens, D), array(heads, D, D), json.loads(line)

    def __call__(self, q, k, v, gate, beta, state=None):
        batch, tokens, heads, _ = v.shape
        self.shape = batch * heads, tokens
        if state is None:
            state = torch.zeros(batch, heads, D, D)
        # A gate below FP16's range is a memory wiped clean either way: exp(-1000) is 0
        gate, beta = gate.clamp(min=-1000)[..., None], beta[..., None]
        parts = [x.float().transpose(1, 2).flatten(0, 1) for x in (q, k, v, gate, beta)]
        parts.append(state.float().flatten(0, 1))
        self.blob = b"".join(x.contiguous().half().numpy().tobytes() for x in parts)
        out, last, self.said = self.ask(1)
        return out.unflatten(0, (batch, heads)).transpose(1, 2), last.unflatten(0, (batch, heads))

    def again(self, repeats=1):
        said = self.ask(repeats)[2]
        return said["milliseconds"], said["npu"]

    def close(self):
        if self.process:
            self.process.stdin.close(), self.process.wait(30)
        self.process = None


def why(source):
    """The exact tests with the graph on the processor. If they pass, look for the step that differs on the NPU."""
    words = [
        sys.executable,
        "-W",
        "ignore",
        "-m",
        "pytest",
        "tests/test_gated_deltanet.py",
        "-q",
        "-x",
    ]
    words += ["-p", "no:cacheprovider", "--impl", f"{source}:cpu"]
    done = subprocess.run(words, capture_output=True, text=True, timeout=300)
    if done.returncode == 1:
        said = [x for x in done.stdout.splitlines() if x.startswith("FAILED")]
        return (
            "The same graph is wrong on the processor too, so look for a mistake in its math.\n"
            + "\n".join(said)
        )
    if done.returncode:
        return "The tests didn't run on the processor, so this doesn't say where the mistake is."
    said = "The same graph passes every test on the processor, which calculates in 32 bits. So its math is right. Either the "
    said += "NPU's compiler gets it wrong, or 16 bits aren't enough. An error of several percent points to the compiler."
    found = subprocess.run(server(source, "--where"), capture_output=True, text=True, timeout=240)
    return f"{said}\n{found.stdout.strip()}"


if __name__ == "__main__":
    if "--why" in sys.argv:
        print(why(sys.argv[1]))
        sys.exit()
    job = "--report" if "--report" in sys.argv else "--compile"
    done = subprocess.run(server(sys.argv[1], job), capture_output=True, text=True, timeout=300)
    print(done.stdout.strip())
    sys.exit(done.stderr[-3000:] if done.returncode else 0)
