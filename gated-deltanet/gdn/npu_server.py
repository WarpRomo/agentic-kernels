"""The Windows half of npu.py: one kernel on the NPU, in a process of its own. Needs npunlock and Intel's compiler.

Reads requests from standard input, a line of JSON and then the arrays, and answers the same way.
Any error ends the process, and one that isn't a plain refusal also leaves a note that stops later runs.
"""

import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import npunlock
import npunlock._native as native
from npunlock.doctor import collect_diagnostics

LANES, WORDS = 4, 32768
USED = 272 + 8192  # words of the second block


def keep_the_program():
    """Keep the program alive until the driver is done with it."""
    view_of, start = native._owned_view, native.InferenceSession.__init__

    def init(self, libraries, program, *, timeout_ms):
        self.kept = []

        def view(data):
            self.kept.append(view_of(data))
            return self.kept[-1]

        native._owned_view = view
        try:
            start(self, libraries, program, timeout_ms=timeout_ms)
        finally:
            native._owned_view = view_of

    native.InferenceSession.__init__ = init


def healthy():
    """npunlock's own check: it runs a small known kernel and compares the answer."""
    found = collect_diagnostics(
        native_dir=None, movi_dll_dir=None, timeout_ms=20000, check_driver=True, full_check=True
    )
    return found["custom_kernel_check"]["status"] == "ok"


def build(source):
    x, y = (npunlock.input(n, shape=(1, LANES * WORDS), dtype="f32") for n in ("first", "second"))
    z = npunlock.custom(x, y, source=Path(source).read_bytes(), carrier="Subtract", name="out")
    program = npunlock.prepare(npunlock.Graph([x, y], [z], name="gdn"), timeout_ms=20000)
    group = npunlock.ActGroupContract(("f32", "f32"), "f32", (WORDS, WORDS), WORDS, LANES)
    program.require(npunlock.CarrierContract((group,), mapping_indices=((0,),)))
    return program.build()


def answer(line, blob=b""):
    sys.stdout.buffer.write(json.dumps(line).encode() + b"\n" + blob)
    sys.stdout.buffer.flush()


def serve(program):
    given, out = program.shared_inputs(), program.shared_output()
    first, second = (given[n].reshape(LANES, WORDS) for n in ("first", "second"))
    result = out.reshape(LANES, WORDS)
    while line := sys.stdin.buffer.readline():
        job = json.loads(line)
        groups, chunks, repeats = job["groups"], job["chunks"], job["repeats"]

        def array(*shape):
            raw = sys.stdin.buffer.read(4 * int(np.prod(shape)))
            return np.frombuffer(raw, np.float32).reshape(shape)

        states = array(groups, LANES, WORDS // 2)
        qk, rest = array(groups, chunks, LANES, WORDS // 2), array(groups, chunks, LANES, USED)
        known = array(groups, chunks, LANES, WORDS // 2) if job["known"] else None
        outs = np.empty((groups, chunks, LANES, WORDS // 4), np.float32)
        finals, times, inside = np.empty_like(states), [], []
        for _ in range(repeats):
            start, npu, checks = time.perf_counter(), 0.0, 0.0
            for g in range(groups):
                first[:, : WORDS // 2] = states[g]
                for c in range(chunks):
                    first[:, WORDS // 2 :] = qk[g, c]
                    second[:, :USED] = rest[g, c]
                    before = time.perf_counter()
                    result.fill(np.nan)  # as in the rehearsal
                    begin = time.perf_counter()
                    program.run(given, outputs={"out": out})
                    end = time.perf_counter()
                    # Only a memory that was rehearsed may go into the next launch
                    if known is not None and (
                        result[:, : WORDS // 2].tobytes() != known[g, c].tobytes()
                    ):
                        raise RuntimeError("The same launch gave another memory than before.")
                    npu += end - begin
                    checks += time.perf_counter() - end + begin - before
                    outs[g, c] = result[:, WORDS // 2 : WORDS * 3 // 4]
                    if c + 1 < chunks:
                        first[:, : WORDS // 2] = result[:, : WORDS // 2]
                finals[g] = result[:, : WORDS // 2]
            times.append((time.perf_counter() - start - checks) * 1e3)
            inside.append(npu * 1e3)
        answer(dict(ok=True, milliseconds=times, npu=inside), outs.tobytes() + finals.tobytes())


def main():
    if sys.argv[2] == "--compile":  # doesn't touch the NPU
        try:
            npunlock.compile_kernel(Path(sys.argv[1]).read_bytes())
        except Exception as error:
            raise SystemExit(str(error)[-3000:]) from None
        return
    source, stop = sys.argv[1], Path(sys.argv[2])
    try:
        keep_the_program()
        if not healthy():
            raise RuntimeError("The NPU failed npunlock's health check before this kernel ran.")
        try:
            program = build(source)
        except Exception as error:  # nothing has run yet
            return answer(dict(ok=False, kind="compile", said=str(error)[-3000:]))
        answer(dict(ok=True))
        serve(program)
        program.close()
        if not healthy():
            raise RuntimeError("The NPU failed npunlock's health check after this kernel ran.")
    except Exception as error:
        said = "".join(traceback.format_exception_only(error))[-1500:]
        stop.write_text(f"{time.ctime()}\n{source}\n{said}", encoding="utf-8")
        answer(dict(ok=False, kind="npu", said=said))
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
