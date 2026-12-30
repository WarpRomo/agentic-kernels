"""The rival on the NPU: Gated DeltaNet with standard OpenVINO operations, in a Windows process.
python openvino_server.py <plain|blocks> <tokens per piece> <DRIVER|PLUGIN compiler>. Speaks like gdn/npu_server.py."""

import json
import sys
import time

import numpy as np
import openvino as ov
import openvino_model as m

D = 128


def main():
    version, piece, compiler = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    m.T, core, compiled = piece, ov.Core(), {}
    out = sys.stdout.buffer
    out.write(b'{"ok": true}\n'), out.flush()
    while line := sys.stdin.buffer.readline():
        job = json.loads(line)
        heads, tokens = job["heads"], job["tokens"]
        assert tokens % piece == 0

        def array(*shape):
            return np.frombuffer(
                sys.stdin.buffer.read(2 * int(np.prod(shape))), np.float16
            ).reshape(shape)

        q, k, v = (array(heads, tokens, D) for _ in range(3))
        gate, beta, state = array(heads, tokens, 1), array(heads, tokens, 1), array(heads, D, D)
        if heads not in compiled:
            config = {"NPU_COMPILER_TYPE": "PLUGIN"} if compiler == "PLUGIN" else {}
            request = core.compile_model(
                m.openvino_model(version, heads, np.float16), "NPU", config
            ).create_infer_request()
            compiled[heads] = (
                request,
                [request.get_input_tensor(i).data for i in range(6)],
                [request.get_output_tensor(i).data for i in range(2)],
            )
        request, given, found = compiled[heads]
        whole, last, times, inside = (
            np.empty((heads, tokens, D), np.float16),
            np.empty((heads, D, D), np.float16),
            [],
            [],
        )
        for _ in range(job["repeats"]):
            start, npu = time.perf_counter(), 0.0
            given[5][:] = state
            for t in range(0, tokens, piece):
                for to, x in zip(given[:5], (q, k, v, gate, beta)):
                    to[:] = x[:, t : t + piece]
                begin = time.perf_counter()
                request.infer()
                npu += time.perf_counter() - begin
                whole[:, t : t + piece] = found[0]
                if t + piece < tokens:
                    given[5][:] = found[1]
            last[:] = found[1]
            times.append((time.perf_counter() - start) * 1e3), inside.append(npu * 1e3)
        out.write(
            json.dumps(dict(ok=True, milliseconds=times, npu=inside)).encode()
            + b"\n"
            + whole.tobytes()
            + last.tobytes()
        )
        out.flush()


main()
