"""Runs an OpenVINO graph on the NPU, in a Windows process. python graph_server.py <graph.py> [device]
Asked by gdn/graph.py: a line of JSON, then the inputs as 16-bit floats.
python graph_server.py <graph.py> --compile    only builds and compiles it, for several numbers of heads
python graph_server.py <graph.py> --report     what one run with 4 heads spends its time on
python graph_server.py <graph.py> --where      a step whose numbers differ between processor and NPU"""

import json
import runpy
import sys
import time
from collections import Counter

import numpy as np
import openvino as ov
from openvino import opset13

D = 128
ALLOWED = {"NPU_COMPILER_TYPE", "NPU_COMPILATION_MODE_PARAMS", "PERFORMANCE_HINT"}


def report(request, heads, tokens):
    request.infer()
    begin = time.perf_counter()
    request.infer()
    took = (time.perf_counter() - begin) * 1e3
    spent, count = Counter(), Counter()
    unit = {"DPU": "matrix hardware", "Shave": "small cores", "DMA": "copies"}
    for part in request.profiling_info:
        # real_time also holds the waiting for a turn, and adds up to many times the run
        if micro := part.cpu_time.total_seconds() * 1e6:
            kind = f"{part.node_type} on {unit.get(part.exec_type, part.exec_type)}"
            spent[kind] += micro
            count[kind] += 1
    print(f"One run, {tokens} tokens and {heads} heads: {took:.2f} ms while being measured.")
    print(
        "Microseconds of work per kind of operation. Units work at the same time, so the sum can be larger:"
    )
    for kind, micro in spent.most_common(12):
        print(f"  {micro:7.0f}  {count[kind]:3} x {kind}")


class Named:
    """OpenVINO's operations, each named after the line of the graph's file that made it."""

    def __init__(self, path):
        self.path = path

    def __getattr__(self, name):
        def make(*given, **more):
            node, frame = getattr(opset13, name)(*given, **more), sys._getframe(1)
            while frame and frame.f_code.co_filename != self.path:
                frame = frame.f_back
            node.set_friendly_name(f"line {frame.f_lineno if frame else '?'}, {name}")
            return node

        return make


def where(file, path, core, config, seconds=150):
    """Find a step that goes wrong on the NPU, though what it's made from is right. The graph is compiled with one
    step as its only output and compared with the processor, and each time half of the steps are ruled out.
    Then the steps before that one are tried in order."""
    began, lengths, most = time.time(), sorted(file["TOKENS"]), file.get("HEADS", 64)
    r, size = np.random.default_rng(0), lambda a: a / np.linalg.norm(a, axis=-1, keepdims=True)
    # Short runs first, because they compile faster. Some faults need exactly 2 heads
    for tokens, heads in [(n, h) for n in lengths for h in (4, 2, 1) if h <= most]:
        q, k, v = (r.normal(size=(heads, tokens, D)) for _ in range(3))
        gate, beta = -r.uniform(0, 0.1, (heads, tokens, 1)), r.uniform(0.1, 1, (heads, tokens, 1))
        given = [size(q), size(k), v, gate, beta, 0.1 * r.normal(size=(heads, D, D))]
        given = [x.astype(np.float16) for x in given]

        def steps():
            results, inputs = file["build"](Named(path), heads, tokens)
            made = ov.Model(results, inputs).get_ordered_ops()
            plain = ("Parameter", "Constant", "Result")
            kept = [o for o in made if o.get_type_name() not in plain]
            kept = [o for o in kept if o.get_output_element_type(0) == ov.Type.f16]
            return kept, inputs, [ov.Model([x], inputs) for x in results]

        def values(only, device):
            made, inputs, _ = steps()
            net = ov.Model([o.output(0) for o in (made if only is None else [made[only]])], inputs)
            settings = config if device == "NPU" else {"INFERENCE_PRECISION_HINT": "f32"}
            found = core.compile_model(net, device, settings)(given).values()
            return [np.array(x).astype(np.float64) for x in found]

        made, _, parts = steps()
        right, seen = values(None, "CPU"), {}

        def off(i):
            if i not in seen:
                # The NPU turns numbers below 2^-14 into 0. That's its rounding, and not what we look for
                gap = np.maximum(np.abs(values(i, "NPU")[0] - right[i]) - 2.0**-14, 0)
                seen[i] = np.linalg.norm(gap) / (np.linalg.norm(right[i]) + 1e-30)
            return seen[i]

        for part in parts:  # the output, then the new state: only the steps that each is made from
            names = {o.get_name() for o in part.get_ordered_ops()}
            needed = [i for i, step in enumerate(made) if step.get_name() in names]
            good, bad = -1, len(needed) - 1
            try:
                i = needed[bad]
                if off(i) < 0.01:
                    continue
                while bad - good > 1:
                    middle = (good + bad) // 2
                    i = needed[middle]
                    good, bad = (middle, bad) if off(i) < 0.01 else (good, middle)
                # A fault can hide when more steps follow. So look for an earlier one in what time is left
                stop = time.time() + 40
                for i in needed[:bad]:
                    if time.time() > stop or not off(i) < 0.01:
                        break
                i = i if i in seen and not seen[i] < 0.01 else needed[bad]
            except RuntimeError:
                said = "The NPU's compiler fails on this step"
            else:
                said = "A step that differs on the NPU"
            came = ", ".join(v.get_node().get_friendly_name() for v in made[i].input_values())
            how = f", {100 * seen[i]:.1f}% off" if i in seen else ""
            return print(
                f"{said}: `{made[i].get_friendly_name()}`, shape {list(made[i].get_output_shape(0))}, with "
                f"{heads} heads and {tokens} tokens{how}. Made from: {came}."
            )
        if time.time() - began > seconds:
            return print(
                f"Out of time after {tokens} tokens with {heads} heads. All were right so far."
            )
    print(
        "No output differs by 1% when it's the only one. So the fault needs the whole graph, or other numbers."
    )


def main():
    path, device = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "NPU"
    job, device = (device, "NPU") if device.startswith("--") else (None, device)
    file, core, compiled, out = runpy.run_path(path), ov.Core(), {}, sys.stdout.buffer
    lengths, most, config = sorted(file["TOKENS"]), file.get("HEADS", 64), file.get("CONFIG", {})
    if set(config) - ALLOWED:
        raise SystemExit(f"CONFIG may only set {sorted(ALLOWED)}")
    if job == "--report":
        config = config | {"PERF_COUNT": True}

    if job == "--where":
        return where(file, path, core, config)

    def request(heads, tokens):
        if (heads, tokens) not in compiled:
            results, given = file["build"](opset13, heads, tokens)
            r = core.compile_model(
                ov.Model(results, given), device, config if device == "NPU" else {}
            ).create_infer_request()
            compiled[heads, tokens] = (
                r,
                [r.get_input_tensor(i).data for i in range(6)],
                [r.get_output_tensor(i).data for i in range(2)],
            )
        return compiled[heads, tokens]

    if job:
        # The compiler can fail for one number of heads and not for the next
        for heads in (4,) if job == "--report" else (1, 2, 3, 4, 16):
            for length in lengths:
                r = request(min(heads, most), length)[0]
        return report(r, heads, lengths[-1]) if job == "--report" else None
    out.write(b'{"ok": true}\n'), out.flush()
    while line := sys.stdin.buffer.readline():
        job = json.loads(line)
        heads, tokens = job["heads"], job["tokens"]

        def array(*shape):
            data = sys.stdin.buffer.read(2 * int(np.prod(shape)))
            return np.frombuffer(data, np.float16).reshape(shape)

        parts = [array(heads, tokens, d) for d in (D, D, D, 1, 1)]
        state = array(heads, D, D)
        whole, last = np.empty((heads, tokens, D), np.float16), np.empty_like(state)
        groups = [(h, min(h + most, heads)) for h in range(0, heads, most)]
        runs, t = [], 0  # the longest run that fits each time, and the shortest one for the rest
        while t < tokens:
            fits = [n for n in lengths if n <= tokens - t] or lengths[:1]
            runs.append((t, fits[-1]))
            t += fits[-1]
        for a, b in groups:
            for _, piece in runs:
                request(b - a, piece)  # compiling isn't timed
        times, inside = [], []
        for _ in range(job["repeats"]):
            start, npu = time.perf_counter(), 0.0
            for a, b in groups:
                now = state[a:b]
                for t, piece in runs:
                    r, given, found = request(b - a, piece)
                    given[5][:] = now
                    n = min(piece, tokens - t)
                    for to, x in zip(given[:5], parts):
                        to[:, :n] = x[a:b, t : t + n]
                        if n < piece:
                            to[:, n:] = 0
                    begin = time.perf_counter()
                    r.infer()
                    npu += time.perf_counter() - begin
                    whole[a:b, t : t + n] = found[0][:, :n]
                    now = found[1]
                last[a:b] = now
            times.append((time.perf_counter() - start) * 1e3), inside.append(npu * 1e3)
        said = json.dumps(dict(ok=True, milliseconds=times, npu=inside)).encode()
        out.write(said + b"\n" + whole.tobytes() + last.tobytes()), out.flush()


main()
