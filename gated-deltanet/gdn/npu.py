"""Gated DeltaNet on Intel's NPU, called from WSL. A bad kernel can hang the NPU's driver, so every kernel
is guarded:

1. It may only use what the rehearsal can follow (no assembly, no preprocessor conditions, no pointer sizes).
2. The input of every launch is first given to the kernel on the processor, with checks for steps outside
   its memory, a limit on the number of steps, and a limit on the stack. Only then does the NPU get it.
   That includes the memory the NPU itself left in the launch before.
3. It runs in its own Windows process, one kernel per process, with a time limit.
4. The NPU's health is checked before and after. After any error on the NPU, nothing runs again until
   someone has looked into it and deleted the note this leaves.

NPU_PYTHON is the Windows Python that has npunlock, NPUNLOCK_MOVITOOLS_DIR (a Windows path) Intel's compiler.
"""

import argparse
import atexit
import hashlib
import json
import os
import re
import selectors
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
BUILD = Path(os.environ.get("AGENT_KERNELS_BUILD", ROOT / "build"))
REHEARSAL = Path(__file__).parent / "npu_rehearsal"
LANES, WORDS, CHUNK, D = 4, 32768, 128, 128
MAX_STEPS = 60_000_000  # the plain kernel takes about 9 million
MAX_STACK = 4096  # bytes. npunlock saw wrong answers from about 7,000
SECONDS = 60  # for one request


class NotAllowed(RuntimeError):
    """The kernel never reached the NPU."""


def note():
    return BUILD / "npu-stopped.txt"


NEEDS_SOMEONE = 75  # tells the loop to stop, and not to blame the kernel


def lint(text):
    """What would make the rehearsal differ from the real thing, or can't be checked by it."""
    joined = re.sub(r"\\[ \t]*\r?\n", "", text)  # a line that ends in \ goes on, also in a comment
    parts = re.compile(r"//[^\n]*|/\*.*?\*/|[\"']", re.S)
    if any(part[0] in "\"'" for part in parts.findall(joined)):
        raise NotAllowed(
            "Text in quotes isn't allowed: a kernel doesn't need it, and it can hide code."
        )
    code = parts.sub(" ", joined)
    if "%:" in code or "??" in code:
        raise NotAllowed("%: and ?? aren't allowed: they are other ways to write #.")
    if text.lstrip()[:1] != "#" or re.findall(r"#\s*include\s*(\S+)", code) != [
        "<npunlock/npu3720_kernel.h>"
    ]:
        raise NotAllowed(
            "The first line has to be the include of npunlock/npu3720_kernel.h, and no other include is allowed."
        )
    if "##" in code:
        raise NotAllowed("## in a macro isn't allowed: it could put a forbidden name together.")
    for word in re.findall(r"#\s*(\w+)", code):
        if word not in ("include", "define", "undef"):
            raise NotAllowed(
                f"#{word} isn't allowed: the check on the processor has to see the same code as the NPU."
            )
    if found := re.search(
        r"\b(asm|__asm\w*|__builtin_shave\w*|__SHAVE\w*|__attribute__\s*\(\(\s*(?!vector_size|aligned|always_inline|noinline)\w+)",
        code,
    ):
        raise NotAllowed(f"{found[0]} isn't allowed: it can't be checked on the processor first.")
    # A pointer has 8 bytes on the processor and 4 on the NPU, so code that asks would differ
    if found := re.search(
        r"\b(sizeof|_Alignof|__alignof\w*|typeof|_Generic|_Pragma|long|goto|\w*(size|ptrdiff|intptr|intmax|fast\d+)_t"
        r"|__(?!fp16\b|attribute__|builtin_shufflevector\b|builtin_convertvector\b)\w+)\b",
        code,
    ):
        raise NotAllowed(
            f"{found[0]} isn't allowed: it can mean something else on the NPU than on the processor."
        )
    if len(re.findall(r"\blayerParams\b", code)) != 2:
        raise NotAllowed("Use layerParams only in ACT_ABI_LOAD_INVOCATION32_OR_RETURN.")


class Rehearsal:
    """The kernel on the processor, once with memory checks and once to measure its stack."""

    def __init__(self, source):
        text = source.read_text(encoding="utf-8")
        lint(text)
        self.running = []
        for name, flags in (
            ("checked", ["-O2", "-fsanitize=address,undefined", "-fno-sanitize-recover"]),
            ("stack", ["-O1"]),
        ):
            key = (
                text
                + (REHEARSAL / "main.c").read_text()
                + (REHEARSAL / "npunlock/npu3720_kernel.h").read_text()
                + str(MAX_STEPS)
            )
            program = (
                BUILD / f"{source.stem}-npu-{name}-{hashlib.sha256(key.encode()).hexdigest()[:12]}"
            )
            if not program.exists():
                BUILD.mkdir(parents=True, exist_ok=True)
                half, piece = (
                    program.with_suffix(f".{os.getpid()}.half"),
                    program.with_suffix(f".{os.getpid()}.o"),
                )
                gcc = [
                    "gcc",
                    "-std=gnu11",
                    "-w",
                    "-mf16c",
                    *flags,
                    f"-DMAX_STEPS={MAX_STEPS}L",
                    f"-I{REHEARSAL}",
                ]
                for words in (
                    [*gcc, "-fsanitize-coverage=trace-pc", "-c", source, "-o", piece],
                    [*gcc, REHEARSAL / "main.c", piece, "-o", half, "-lm"],
                ):
                    done = subprocess.run(words, capture_output=True, text=True)
                    if done.returncode:
                        raise NotAllowed(
                            "It doesn't compile for the check on the processor:\n"
                            + done.stderr[-3000:]
                        )
                piece.unlink(), half.replace(program)
            self.running.append(program)
        self.running = [
            subprocess.Popen(
                [p], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
            )
            for p in self.running
        ]
        self.steps = self.stack = 0

    def launch(self, first, second):
        """first, second: [4, WORDS]. Returns what the kernel would write."""
        outs = []
        for lane in range(LANES):
            for which, process in enumerate(self.running):
                try:
                    process.stdin.write(first[lane].tobytes() + second[lane].tobytes())
                    process.stdin.flush()
                except BrokenPipeError:
                    pass
                raw = process.stdout.read(16 + 4 * WORDS)
                if len(raw) < 16 + 4 * WORDS:
                    said = process.stderr.read().decode()
                    said = "\n".join(x for x in said.splitlines() if x.strip())[:1500]
                    raise NotAllowed("Stopped on the processor, before the NPU saw it:\n" + said)
                steps, stack = np.frombuffer(raw[:16], np.int64)
                if which:
                    self.stack = max(self.stack, int(stack))
                    if stack > MAX_STACK:
                        raise NotAllowed(
                            f"It uses {stack} bytes of stack, and {MAX_STACK} is the limit. The end of the output block is free to use."
                        )
                else:
                    self.steps = max(self.steps, int(steps))
                    outs.append(np.frombuffer(raw[16:], np.float32))
        return np.stack(outs)

    def close(self):
        for process in self.running:
            process.kill()


def first_look(source):
    """Rehearse a short, an odd and a full launch, without checking the answers. What the guard
    would refuse later, such as too much stack, is then found before a kernel is tested."""
    rehearsal, random = Rehearsal(source), np.random.default_rng(0)
    try:
        for tokens in (1, 77, 128):
            first = random.standard_normal((LANES, WORDS), np.float32)
            first[:, D * D :] = (
                random.uniform(-0.3, 0.3, (LANES, 2 * D * D)).astype(np.float16).view(np.float32)
            )
            second = np.zeros((LANES, WORDS), np.float32)
            second[:, 0], second[:, 16:272] = tokens, random.uniform(0.5, 1, (LANES, 256))
            values = random.standard_normal((LANES, D * D)).astype(np.float16)
            second[:, 272 : 272 + D * D // 2] = values.view(np.float32)
            rehearsal.launch(first, second)
    finally:
        rehearsal.close()
    return rehearsal.steps, rehearsal.stack


def windows(path):
    return subprocess.run(
        ["wslpath", "-w", str(path)], capture_output=True, text=True, check=True
    ).stdout.strip()


def windows_env():
    names = os.environ.get("WSLENV", "") + ":NPUNLOCK_MOVITOOLS_DIR:PYTHONDONTWRITEBYTECODE"
    return os.environ | {"WSLENV": names, "PYTHONDONTWRITEBYTECODE": "1"}


class Server:
    """The kernel on the NPU, in a Windows process."""

    def __init__(self, source):
        if note().exists():
            raise RuntimeError(
                f"The NPU is off limits until someone has looked into this and deleted {note()}:\n{note().read_text()}"
            )
        BUILD.mkdir(parents=True, exist_ok=True)
        python = os.environ.get("NPU_PYTHON")
        if not python:
            raise RuntimeError("Set NPU_PYTHON to the Windows Python that has npunlock.")
        words = [
            python,
            windows(Path(__file__).with_name("npu_server.py")),
            windows(source),
            windows(BUILD) + "\\" + note().name,
        ]
        self.process = subprocess.Popen(
            words, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=windows_env()
        )
        self.waiting = selectors.DefaultSelector()
        self.waiting.register(self.process.stdout, selectors.EVENT_READ)
        self.buffer = b""
        said = self.answer()
        if not said["ok"]:
            self.process.wait()
            raise (NotAllowed if said["kind"] == "compile" else RuntimeError)(said["said"])

    def read(self, enough, until):
        while not enough(self.buffer):
            if not self.waiting.select(max(0, until - time.monotonic())):
                self.process.kill()
                note().write_text(f"{time.ctime()}\nno answer from the NPU's process in time\n")
                raise RuntimeError("The NPU didn't answer in time.")
            more = os.read(self.process.stdout.fileno(), 1 << 20)
            if not more:
                if not note().exists():
                    note().write_text(
                        f"{time.ctime()}\nthe NPU's process ended without an answer\n"
                    )
                raise RuntimeError("The NPU's process ended without an answer.")
            self.buffer += more

    def answer(self, size=0, seconds=SECONDS):
        until = time.monotonic() + seconds
        self.read(lambda b: b"\n" in b, until)
        line, _, self.buffer = self.buffer.partition(b"\n")
        said = json.loads(line)
        if size and said["ok"]:
            self.read(lambda b: len(b) >= size, until)
            blob, self.buffer = self.buffer[:size], self.buffer[size:]
            return said, blob
        return (said, b"") if size else said

    def ask(self, job, states, qk, rest, known=None):
        """known: the memory after each chunk, as rehearsed. The NPU's process stops if it gets another."""
        job = job | dict(known=known is not None)
        arrays = [states, qk, rest] + ([known] if known is not None else [])
        self.process.stdin.write(
            json.dumps(job).encode() + b"\n" + b"".join(x.tobytes() for x in arrays)
        )
        self.process.stdin.flush()
        groups, chunks = job["groups"], job["chunks"]
        said, blob = self.answer(
            4 * groups * LANES * (chunks * WORDS // 4 + WORDS // 2),
            SECONDS * max(1, job["repeats"] // 10),
        )
        if not said["ok"]:
            raise RuntimeError(said["said"])
        a = np.frombuffer(blob, np.float32)
        cut = groups * chunks * LANES * WORDS // 4
        return a[:cut].reshape(groups, chunks, LANES, -1), a[cut:].reshape(groups, LANES, -1), said

    def close(self):
        """Lets it check the NPU once more on its way out."""
        if self.process.poll() is None:
            self.process.stdin.close()
            try:
                self.process.wait(60)
            except subprocess.TimeoutExpired:
                self.process.kill()


def pack(q, k, v, gate, beta, state):
    """The blocks the kernels read. One lane is one head, one chunk up to 128 tokens."""
    batch, tokens, heads, d = v.shape
    assert q.shape == k.shape == v.shape and d == D
    units, chunks = batch * heads, -(-tokens // CHUNK)
    groups = -(-units // LANES)
    per_head = lambda x: x.transpose(1, 2).flatten(0, 1)  # noqa: E731  [units, tokens, ...]
    q, k, v = (per_head(x.cpu().float()).half().numpy() for x in (q, k, v))
    decay, beta = (per_head(x.cpu().float()).numpy() for x in (gate.exp(), beta))
    states = np.zeros((groups * LANES, WORDS // 2), np.float32)
    if state is not None:
        states[:units] = state.cpu().float().reshape(units, -1).numpy()
    qk = np.zeros((groups * LANES, chunks, 2, CHUNK, D), np.float16)
    rest = np.zeros((groups * LANES, chunks, 272 + 8192), np.float32)
    for c in range(chunks):
        a, b = c * CHUNK, min(tokens, (c + 1) * CHUNK)
        n = b - a
        qk[:units, c, 0, :n], qk[:units, c, 1, :n] = q[:, a:b], k[:, a:b]
        rest[:units, c, 0] = n
        rest[:units, c, 16 : 16 + n], rest[:units, c, 144 : 144 + n] = decay[:, a:b], beta[:, a:b]
        rest[:units, c, 272:].view(np.float16).reshape(units, CHUNK, D)[:, :n] = v[:, a:b]
    turn = lambda x: x.reshape(groups, LANES, chunks, -1).swapaxes(1, 2).copy()  # noqa: E731
    return (
        states.reshape(groups, LANES, -1),
        turn(np.ascontiguousarray(qk).view(np.float32)),
        turn(rest),
    )


def unpack(outs, finals, shape, device):
    batch, tokens, heads, _ = shape
    outs = outs.swapaxes(1, 2).copy().view(np.float16).reshape(-1, outs.shape[1] * CHUNK, D)
    outs = torch.from_numpy(outs[: batch * heads, :tokens].astype(np.float32))
    out = outs.reshape(batch, heads, tokens, D).transpose(1, 2).to(device)
    return out, torch.from_numpy(finals.reshape(-1, D, D)[: batch * heads].copy()).reshape(
        batch, heads, D, D
    ).to(device)


class Kernel:
    """A guarded kernel, called like every other implementation. on_npu=False only rehearses."""

    def __init__(self, source, on_npu=True):
        self.source, self.on_npu, self.rehearsal, self.server = (
            Path(source).resolve(),
            on_npu,
            None,
            None,
        )

    def rehearse(self, states, qk, rest):
        self.rehearsal = self.rehearsal or Rehearsal(self.source)
        groups, chunks = qk.shape[:2]
        outs, finals = (
            np.empty((groups, chunks, LANES, WORDS // 4), np.float32),
            np.empty_like(states),
        )
        first, second = np.zeros((2, LANES, WORDS), np.float32)
        for g in range(groups):
            first[:, : WORDS // 2] = states[g]
            for c in range(chunks):
                first[:, WORDS // 2 :], second[:, : rest.shape[-1]] = qk[g, c], rest[g, c]
                wrote = self.rehearsal.launch(first, second)
                outs[g, c], first[:, : WORDS // 2] = (
                    wrote[:, WORDS // 2 : WORDS * 3 // 4],
                    wrote[:, : WORDS // 2],
                )
            finals[g] = first[:, : WORDS // 2]
        return outs, finals

    def __call__(self, q, k, v, gate, beta, state=None):
        blocks = pack(q, k, v, gate, beta, state)
        outs, finals = self.rehearse(*blocks)
        if self.on_npu:
            if self.server is None:
                self.server = Server(self.source)
                atexit.register(self.close)
            outs, finals = self.step_by_step(*blocks)
        return unpack(outs, finals, v.shape, v.device)

    def step_by_step(self, states, qk, rest):
        """One chunk at a time on the NPU, each rehearsed with the memory the NPU left before it."""
        groups, chunks = qk.shape[:2]
        outs, known, memory = [], [], states
        for c in range(chunks):
            now = memory, qk[:, c : c + 1], rest[:, c : c + 1]
            if c:  # the first one has just been rehearsed
                self.rehearse(*now)
            wrote, memory, _ = self.server.ask(dict(groups=groups, chunks=1, repeats=1), *now)
            outs.append(wrote), known.append(memory)
        known = np.stack(known, 1)
        self.last = dict(groups=groups, chunks=chunks), (states, qk, rest, known)
        return np.concatenate(outs, 1), memory

    def again(self, repeats=1):
        """Run the last inputs again, which have been rehearsed. Returns the milliseconds of each run,
        from arrays in Windows' memory to arrays there, and how much of that the launches took."""
        job, blocks = self.last
        said = self.server.ask(job | dict(repeats=repeats), *blocks)[2]
        return said["milliseconds"], said["npu"]

    def close(self):
        for part in (self.server, self.rehearsal):
            if part:
                part.close()
        self.server = self.rehearsal = None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compile a kernel for the processor and the NPU, without running it."
    )
    parser.add_argument("source", type=Path)
    parser.add_argument(
        "--report", action="store_true", help="say what the check on the processor saw"
    )
    args = parser.parse_args()
    source = args.source.resolve()
    try:
        steps, stack = first_look(source)
    except NotAllowed as error:
        sys.exit(str(error))
    if args.report:
        print(
            f"On the processor, one core took {steps:,} steps (branches and loop rounds) and {stack:,} bytes of stack."
        )
        sys.exit()
    words = [
        os.environ["NPU_PYTHON"],
        windows(Path(__file__).with_name("npu_server.py")),
        windows(source),
        "--compile",
    ]
    done = subprocess.run(words, capture_output=True, text=True, env=windows_env())
    sys.exit(done.stdout + done.stderr if done.returncode else 0)
