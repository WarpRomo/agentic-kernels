"""Flash Attention on an Intel GPU, on PyTorch's own queue and memory. Nothing is copied to or from
the CPU. The first call compiles intel.cpp with g++, and the kernel with Intel's compiler."""

import ctypes
import math
import re
import sys
import threading
from functools import cache
from importlib import metadata
from pathlib import Path

import torch

from agentic_kernels.library import FILES, HERE, compile_library

KERNELS = FILES / "flash-attention" / "kernels" / "intel"
RUNS_HERE = sys.platform == "linux"
lock = threading.Lock()


@cache
def bridge():
    """intel.cpp, compiled with the headers of Intel's library that came with PyTorch."""
    try:
        files = metadata.files("intel-sycl-rt") or []
        header = next(
            Path(f.locate()).resolve() for f in files if f.as_posix().endswith("sycl/sycl.hpp")
        )
        library = next(Path(f.locate()).resolve() for f in files if f.name == "libsycl.so")
    except (metadata.PackageNotFoundError, StopIteration):
        raise RuntimeError("flash_attention: PyTorch's package intel-sycl-rt isn't there") from None
    include = header.parent.parent
    flags = ["-w", f"-I{include}", f"-I{include / 'sycl'}", f"-L{library.parent}", "-lsycl"]
    found = ctypes.CDLL(str(compile_library(HERE / "intel.cpp", flags)))
    pointer = ctypes.c_void_p
    found.problem.restype = ctypes.c_char_p
    found.compile.restype = pointer
    found.compile.argtypes = [pointer, ctypes.c_char_p, ctypes.c_char_p]
    found.attention.argtypes = [pointer] * 7 + [ctypes.c_int] * 6 + [ctypes.c_float]
    return found


@cache
def program(device, d, causal):
    queue = torch.xpu.current_stream(device).sycl_queue
    # Through OpenCL v4 is the faster one for 128 channels with a mask too. From here v3 is, by about
    # 10%: v4 then nearly fills the registers, and this way of calling seems to need a few of them.
    name = "v3_agent_loop.cl" if d == 128 and causal else "v4_long_run.cl"
    source = (KERNELS / name).read_text(encoding="utf-8")
    line = re.search(r"// ROWS 64:(\d+) 128:(\d+)", source)
    rows = int(line[1] if d == 64 else line[2])  # rows of Q that one thread takes
    options = f"-DD={d} -DM={rows} -DCAUSAL={int(causal)} -cl-std=CL3.0 -cl-mad-enable "
    options += "-cl-intel-256-GRF-per-thread"
    made = bridge().compile(queue, source.encode(), options.encode())
    if not made:
        said = bridge().problem().decode(errors="replace")
        raise RuntimeError(
            "flash_attention: Intel's compiler couldn't build the kernel. It needs libocloc, from "
            f"the package intel-ocloc. It said: {said}"
        )
    return made, rows


def attention(q, k, v, causal):
    q, k, v = (x.contiguous() for x in (q, k, v))
    # It reads 4 bytes at a time at least. A slice of a larger tensor can start in between.
    q, k, v = (x.clone() if x.data_ptr() % 16 else x for x in (q, k, v))
    heads, d = math.prod(q.shape[:-2]), q.shape[-1]
    q_length, kv_length = q.shape[-2], k.shape[-2]
    with lock:  # two threads may make the first call at the same time
        made, rows = program(q.device, d, causal)
    padded = (kv_length + 15) // 16 * 16
    out = torch.empty_like(q)
    packed = torch.empty(heads * padded * d, dtype=q.dtype, device=q.device)
    pointers = (x.data_ptr() for x in (q, k, v, packed, out))
    queue = torch.xpu.current_stream(q.device).sycl_queue
    sizes = heads, q_length, kv_length, padded, d, rows
    scale = math.log2(math.e) / math.sqrt(d)
    if bridge().attention(queue, made, *pointers, *sizes, scale):
        raise RuntimeError(f"flash_attention: {bridge().problem().decode(errors='replace')}")
    return out
