"""The same step on the NPU, the processor and the Intel GPU of one computer, time and energy. Runs on Windows itself.

python race_chips.py --run npu:ours npu:llamacpp@128 cpu:op gpu:op --case 1024,16 [--seconds 8] [--output file.json]

A name is a chip and a graph: ours (v1_blocks.py), op (OpenVINO's own operation), or llamacpp@<tokens per chunk>.
With PyTorch installed there's also npu:pytorch, our graph through agentic_kernels, and cpu:pytorch, a plain loop over the
tokens. Both get bfloat16 tensors shaped like a model's. All take
turns in a new random order every round. A time runs from arrays in memory to arrays in memory, so copies count.
floor@empty, floor@math and floor@half only show how much room is left, see floor.py. Their answers are wrong on purpose.
With --seconds each one also runs that long without a break, and we read what the whole processor package used
meanwhile, and what it used while nothing ran.
"""

import argparse
import json
import os
import platform
import random
import runpy
import time
from pathlib import Path

import numpy as np
import openvino as ov
from energy import Meter
from openvino import opset13

HERE, D = Path(__file__).resolve().parent, 128
GRAPHS = {
    "ours": HERE.parents[1] / "kernels" / "npu-graph" / "v1_blocks.py",
    "op": HERE / "rivals" / "openvino_op.py",
    "llamacpp": HERE / "rivals" / "llamacpp.py",
    "floor": HERE / "floor.py",
}


def inputs(tokens, heads, seed=0):
    r, size = np.random.default_rng(seed), lambda a: a / np.linalg.norm(a, axis=-1, keepdims=True)
    q, k, v = (r.normal(size=(heads, tokens, D)) for _ in range(3))
    gate, beta = -r.uniform(0, 0.1, (heads, tokens, 1)), r.uniform(0.1, 1, (heads, tokens, 1))
    state = 0.1 * r.normal(size=(heads, D, D))
    return [x.astype(np.float16) for x in (size(q), size(k), v, gate, beta, state)]


def exact(q, k, v, gate, beta, state):
    q, k, v, gate, beta, state = (x.astype(np.float64) for x in (q, k, v, gate, beta, state))
    out = np.empty_like(v)
    for t in range(v.shape[1]):
        state = state * np.exp(gate[:, t, :, None])
        change = beta[:, t] * (v[:, t] - np.einsum("hk,hkv->hv", k[:, t], state))
        state = state + k[:, t, :, None] * change[:, None]
        out[:, t] = np.einsum("hk,hkv->hv", q[:, t], state) / D**0.5
    return out, state


class Runner:
    def __init__(self, core, name):
        self.device, graph = name.split(":")
        assert name != "npu:op", "only for cpu and gpu"
        graph, _, chunk = graph.partition("@")
        os.environ["CHUNK"] = chunk if chunk.isdigit() else "16"
        self.core, self.file, self.made = core, runpy.run_path(str(GRAPHS[graph])), {}
        self.build = self.file[chunk] if graph == "floor" else self.file["build"]

    def request(self, heads, tokens):
        if (heads, tokens) not in self.made:
            results, given = self.build(opset13, heads, tokens)
            config = (
                self.file["CONFIG"] if self.device == "npu" else {"PERFORMANCE_HINT": "LATENCY"}
            )
            r = self.core.compile_model(ov.Model(results, given), self.device.upper(), config)
            r = r.create_infer_request()
            ins = [r.get_input_tensor(i).data for i in range(6)]
            self.made[heads, tokens] = r, ins, [r.get_output_tensor(i).data for i in range(2)]
        return self.made[heads, tokens]

    def __call__(self, parts, out, last):
        *parts, state = parts
        heads, tokens = parts[0].shape[:2]
        most, lengths = self.file["HEADS"], sorted(self.file["TOKENS"])
        for a in range(0, heads, most):
            b, t, now = min(a + most, heads), 0, state[a : a + most]
            while t < tokens:
                n = [x for x in lengths if x <= tokens - t][-1]
                r, given, found = self.request(b - a, n)
                given[5][:] = now
                for to, x in zip(given, parts):
                    to[:] = x[a:b, t : t + n]
                r.infer()
                out[a:b, t : t + n], now, t = found[0], found[1], t + n
            last[a:b] = now


class PyTorch:
    def __init__(self, name):
        import sys

        import torch

        sys.path.insert(0, str(HERE.parents[2]))
        from agentic_kernels import gated_deltanet_npu

        self.torch, self.seen = torch, None
        self.function = gated_deltanet_npu if name.startswith("npu") else self.loop

    def loop(self, q, k, v, gate, beta, initial_state, output_final_state):
        q, k, v, gate, beta = (x.transpose(1, 2).float() for x in (q, k, v, gate, beta))
        state, outs = initial_state.float(), []
        gate, beta = gate.exp()[..., None, None], beta[..., None]
        for t in range(v.shape[2]):
            state, key = state * gate[:, :, t], k[:, :, t, None]
            change = beta[:, :, t] * (v[:, :, t] - (key @ state)[:, :, 0])
            state = state + key.transpose(2, 3) * change[:, :, None]
            outs.append((q[:, :, t, None] @ state)[:, :, 0])
        return self.torch.stack(outs, 1) * D**-0.5, state

    def __call__(self, parts, out, last):
        if self.seen is not parts:  # not timed: the first call of a case is the check
            turn = lambda x: self.torch.from_numpy(x).transpose(0, 1)[None].contiguous()  # noqa: E731
            *most, gate, beta, state = parts
            self.given = [turn(x).bfloat16() for x in most]
            self.given += [turn(gate[..., 0]).float(), turn(beta[..., 0]).bfloat16()]
            self.given.append(self.torch.from_numpy(state)[None])
            self.seen = parts
        with self.torch.inference_mode():
            whole, final = self.function(
                *self.given[:5], initial_state=self.given[5], output_final_state=True
            )
            float(final[0, 0, 0, 0])
        self.answer = whole, final

    def check(self, out, last):
        whole, final = self.answer
        out[:], last[:] = whole[0].transpose(0, 1).half().numpy(), final[0].half().numpy()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--run", nargs="+", required=True)
    parser.add_argument("--case", nargs="+", default=["128,4", "1024,4", "1024,16", "4096,16"])
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--seconds", type=float, default=0)
    parser.add_argument("--turns", type=int, default=3, help="how often each runs for --seconds")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    core, results = ov.Core(), []
    runners = {
        name: PyTorch(name) if name.endswith(":pytorch") else Runner(core, name)
        for name in args.run
    }
    about = {
        "openvino": ov.__version__,
        "system": platform.platform(),
        "chips": {d: core.get_property(d, "FULL_DEVICE_NAME") for d in core.available_devices},
        "npu_driver": str(core.get_property("NPU", "NPU_DRIVER_VERSION")),
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    for case in args.case:
        tokens, heads = map(int, case.split(","))
        given = inputs(tokens, heads)
        right, times, errors = exact(*given), {}, {}
        out, last = np.empty_like(given[2]), np.empty_like(given[5])
        for name, run in runners.items():
            try:
                run(given, out, last)
            except RuntimeError as problem:
                if "DEVICE_LOST" in str(problem):
                    raise
                print(f"{case} {name}: doesn't compile or run: {str(problem)[-160:]!r}", flush=True)
                continue
            if isinstance(run, PyTorch):
                run.check(out, last)
            off = [np.linalg.norm(a - b) / np.linalg.norm(b) for a, b in zip((out, last), right)]
            errors[name] = float(max(off))
            if errors[name] < 0.006 or ":floor" in name:
                times[name] = []
        for round_ in range(args.rounds + 2):
            for name in random.sample(list(times), len(times)):
                begin = time.perf_counter()
                runners[name](given, out, last)
                if round_ > 1:
                    times[name].append((time.perf_counter() - begin) * 1e3)
        energy = {}
        if args.seconds:
            meter = Meter()
            for _ in range(args.turns):
                for name in random.sample(["nothing", *times], len(times) + 1):
                    time.sleep(1)
                    (joules, start), count = meter.fresh(), 0
                    while time.perf_counter() - start < args.seconds:
                        time.sleep(0.05) if name == "nothing" else runners[name](given, out, last)
                        count += 1
                    more, end = meter.fresh()
                    energy.setdefault(name, []).append([more - joules, end - start, count])
        for name, error in errors.items():
            line = f"{tokens:5} tokens, {heads:2} heads  {name:16}"
            if name not in times:
                print(f"{line} WRONG, {100 * error:.1f}% off")
                continue
            low, middle, high = np.percentile(times[name], [25, 50, 75])
            line += f"{middle:8.2f} ms ({low:.2f} to {high:.2f}), {100 * error:.2f}% off"
            if energy:
                idle = np.median([j / s for j, s, _ in energy["nothing"]])
                whole = np.median([j / n for j, _, n in energy[name]])
                above = np.median([(j - idle * s) / n for j, s, n in energy[name]])
                line += (
                    f", {1e3 * whole:.1f} mJ per run, {1e3 * above:.1f} above idle ({idle:.1f} W)"
                )
            print(line, flush=True)
        results.append(
            dict(tokens=tokens, heads=heads, milliseconds=times, errors=errors, energy=energy)
        )
    if args.output:
        args.output.write_text(json.dumps(dict(environment=about, results=results), indent=1))


if __name__ == "__main__":
    main()
