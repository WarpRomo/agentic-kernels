"""Run a kernel from kernels/cpu/ on this computer's processor.

`run.seconds` holds the time of the last call. THREADS sets how many threads a kernel gets.
"""

import ctypes
import os
import threading
import time

import torch

from attention.build import ROOT, build

KERNELS = ROOT / "kernels" / "cpu"
THREADS = int(os.environ.get("THREADS", os.cpu_count()))


class Kernel:
    def __init__(self, source):
        self.source, self.functions, self.seconds = source, {}, None
        self.lock = threading.Lock()

    def defines(self, q):
        """A kernel that can do bfloat16 is compiled for it with -DBF16. Every one can do float16."""
        if q.dtype == torch.float16:
            return []
        if q.dtype != torch.bfloat16 or "#ifdef BF16" not in self.source.read_text():
            raise ValueError(f"{self.source.name} can't do {q.dtype}")
        return ["BF16"]

    def __call__(self, q, k, v, causal=False):
        with self.lock:  # two threads may make the first call at the same time
            if q.dtype not in self.functions:
                function = ctypes.CDLL(str(build(self.source, "cpu", self.defines(q)))).attention
                function.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 6
                self.functions[q.dtype] = function
        assert q.dtype == k.dtype == v.dtype and q.shape[-1] in (64, 128)
        assert k.shape == v.shape == (*q.shape[:2], k.shape[2], q.shape[3]) and k.shape[2] > 0
        batch, heads, q_length, d = q.shape
        q, k, v = (x.contiguous() for x in (q, k, v))
        out = torch.empty_like(q)
        pointers = (x.data_ptr() for x in (q, k, v, out))
        begin = time.perf_counter()
        code = self.functions[q.dtype](
            *pointers, batch * heads, q_length, k.shape[2], d, int(causal), THREADS
        )
        self.seconds = time.perf_counter() - begin
        if code:
            raise RuntimeError(f"the kernel returned {code}")
        return out
