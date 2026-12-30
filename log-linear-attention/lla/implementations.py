"""Every implementation as a function (q, k, v, decay, weight) -> out.

`seconds` holds the time of the last call. CHIP picks the chip: nvidia or cpu.
"""

import ctypes
import os
import time
from pathlib import Path

import torch

from lla.build import ROOT, build, device_arch
from lla.inputs import D
from lla.reference import direct, levels_for

CHIP = os.environ.get("CHIP") or ("nvidia" if torch.cuda.is_available() else "cpu")
DEVICE = {"nvidia": "cuda", "cpu": "cpu"}[CHIP]
KERNELS = ROOT / "kernels" / CHIP
SUFFIX = {"nvidia": ".cu", "cpu": ".cpp"}[CHIP]
THREADS = int(os.environ.get("THREADS", os.cpu_count()))


class Kernel:
    """A C function from a kernel file. A kernel that needs room for its own tables says so with
    extern "C" size_t workspace_bytes(int heads, int tokens, int levels). It isn't cleared."""

    def __init__(self, source):
        self.source, self.function, self.seconds = source, None, None

    def load(self):
        arch = "cpu" if CHIP == "cpu" else device_arch()
        library = ctypes.CDLL(str(build(self.source, arch)))
        self.function = library.log_linear_attention
        self.function.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 3
        self.function.argtypes += [ctypes.c_int if CHIP == "cpu" else ctypes.c_void_p]
        self.workspace = getattr(library, "workspace_bytes", None)
        if self.workspace:
            self.workspace.argtypes, self.workspace.restype = [ctypes.c_int] * 3, ctypes.c_size_t

    def __call__(self, q, k, v, decay, weight):
        if self.function is None:
            self.load()
        heads, tokens, d = q.shape
        levels = levels_for(tokens)
        assert q.shape == k.shape == v.shape and d == D and weight.shape == (heads, tokens, levels)
        assert q.dtype == k.dtype == v.dtype == torch.float16
        assert decay.dtype == weight.dtype == torch.float32 and decay.shape == (heads, tokens)
        given = [x.contiguous() for x in (q, k, v, decay, weight)]
        out = torch.empty_like(given[0])
        size = self.workspace(heads, tokens, levels) if self.workspace else 1
        room = torch.empty(size, dtype=torch.uint8, device=q.device)
        pointers = [x.data_ptr() for x in (*given, out, room)]
        last = THREADS if CHIP == "cpu" else torch.cuda.current_stream().cuda_stream
        begin = time.perf_counter()
        code = self.function(*pointers, heads, tokens, levels, last)
        self.seconds = time.perf_counter() - begin
        if code:
            raise RuntimeError(f"the kernel returned {code}")
        return out


class PyTorch:
    """The formula in reference.py with PyTorch's own matrix multiplies, in 32 bits."""

    seconds = None

    def __call__(self, *inputs):
        begin = time.perf_counter()
        out = direct(*inputs, torch.float32).half()
        self.seconds = time.perf_counter() - begin
        return out


IMPLEMENTATIONS = {"pytorch": PyTorch()}
for path in sorted(KERNELS.glob(f"v*{SUFFIX}")):
    IMPLEMENTATIONS[path.stem.split("_")[0]] = Kernel(path)


def get(name):
    """ "v0" or a path to a kernel. "v0:again" is v0 under a second name, to show the noise."""
    base = name.partition(":")[0]
    return Kernel(Path(base).resolve()) if base.endswith(SUFFIX) else IMPLEMENTATIONS[base]
