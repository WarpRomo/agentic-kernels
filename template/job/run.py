"""Compile a kernel and call it. `python -m job.run <kernel>` only compiles it."""

import ctypes
import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BUILD = Path(os.environ.get("AGENT_KERNELS_BUILD", ROOT / "build"))
FLAGS = ["-O3", "-std=c++17", "-march=native", "-fopenmp", "-fPIC", "-shared"]


def build(source):
    """The library. It's compiled again only when the source or the flags change."""
    code = Path(source).read_bytes() + " ".join(FLAGS).encode()
    target = BUILD / f"{Path(source).stem}-{hashlib.sha256(code).hexdigest()[:12]}.so"
    if not target.exists():
        BUILD.mkdir(parents=True, exist_ok=True)
        half = target.with_suffix(f".{os.getpid()}")
        subprocess.run(["g++", *FLAGS, "-o", str(half), str(source)], check=True)
        half.replace(target)
    return target


class Kernel:
    """`seconds` holds the time of the last call."""

    def __init__(self, source, threads=None):
        self.source, self.threads = Path(source).resolve(), threads or os.cpu_count()
        self.function = ctypes.CDLL(str(build(self.source))).kernel
        self.function.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3

    def __call__(self, matrix, vector, out=None):
        rows, columns = matrix.shape
        out = np.empty(rows, np.float32) if out is None else out
        begin = time.perf_counter()
        code = self.function(
            matrix.ctypes.data, vector.ctypes.data, out.ctypes.data, rows, columns, self.threads
        )
        self.seconds = time.perf_counter() - begin
        if code:
            raise RuntimeError(f"the kernel returned {code}")
        return out


if __name__ == "__main__":
    build(sys.argv[1])
