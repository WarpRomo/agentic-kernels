"""Run a kernel from kernels/cpu/ on this computer's processor.

`run.seconds` holds the time of the last call. THREADS sets how many threads a kernel gets.
"""

import ctypes
import os
import time

import torch

from attention.build import ROOT, build

KERNELS = ROOT / "kernels" / "cpu"
THREADS = int(os.environ.get("THREADS", os.cpu_count()))


class Kernel:
    def __init__(self, source):
        self.source, self.function, self.seconds = source, None, None

    def __call__(self, q, k, v, causal=False):
        if self.function is None:
            self.function = ctypes.CDLL(str(build(self.source, "cpu"))).attention
            self.function.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 6
        assert q.dtype == k.dtype == v.dtype == torch.float16 and q.shape[-1] in (64, 128)
        batch, heads, q_length, d = q.shape
        q, k, v = (x.contiguous() for x in (q, k, v))
        out = torch.empty_like(q)
        pointers = (x.data_ptr() for x in (q, k, v, out))
        begin = time.perf_counter()
        code = self.function(
            *pointers, batch * heads, q_length, k.shape[2], d, int(causal), THREADS
        )
        self.seconds = time.perf_counter() - begin
        if code:
            raise RuntimeError(f"the kernel returned {code}")
        return out
