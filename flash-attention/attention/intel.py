"""Run a kernel from kernels/intel/ on an Intel GPU, through OpenCL.

Takes and returns ordinary CPU tensors. `run.seconds` holds the time the GPU spent on the last
call, packing included and copies to and from the CPU excluded.
"""

import ctypes
import itertools
import math
import re
import sys
from pathlib import Path

import numpy as np
import pyopencl as cl
import torch

from attention.build import ROOT

KERNELS = ROOT / "kernels" / "intel"
FLAGS = cl.mem_flags
PIECE = 8 << 20  # bytes. Under WSL2, one copy of 32 MB or more crashes the driver


def find_device():
    for platform in cl.get_platforms():
        for device in platform.get_devices(cl.device_type.GPU):
            if "intel" in device.vendor.lower():
                return device
    raise RuntimeError("no Intel GPU with OpenCL")


class Kernel:
    def __init__(self, source, rows=None):
        self.source = source.read_text()
        self.rows = rows  # rows of Q per sub-group, or None for the default
        # A kernel sets its own default with a line like "// ROWS 64:1 128:1".
        line = re.search(r"// ROWS 64:(\d+) 128:(\d+)", self.source)
        self.default = {64: int(line[1]), 128: int(line[2])} if line else {64: 1, 128: 1}
        self.device = find_device()
        self.context = cl.Context([self.device])
        profiling = cl.command_queue_properties.PROFILING_ENABLE
        self.queue = cl.CommandQueue(self.context, properties=profiling)
        self.programs = {}
        self.seconds = None

    def program(self, d, causal):
        if (d, causal) not in self.programs:
            rows = self.rows or self.default[d]
            options = f"-DD={d} -DM={rows} -DCAUSAL={int(causal)} -cl-std=CL3.0"
            options += " -cl-mad-enable -cl-intel-256-GRF-per-thread"
            built = cl.Program(self.context, self.source).build(options)
            self.programs[d, causal] = rows, cl.Kernel(built, "pack"), cl.Kernel(built, "attention")
        return self.programs[d, causal]

    def upload(self, *tensors):
        flags = FLAGS.READ_ONLY | FLAGS.COPY_HOST_PTR
        return [cl.Buffer(self.context, flags, hostbuf=x.contiguous().numpy()) for x in tensors]

    def launch(self, buffers, shape, kv_length, causal):
        """Queue the work. `buffers` is q, k, v. Returns the output buffer and the events."""
        batch, heads, q_length, d = shape
        heads *= batch
        rows, pack, attention = self.program(d, causal)
        padded = (kv_length + 15) // 16 * 16
        packed = cl.Buffer(self.context, FLAGS.READ_WRITE, heads * padded * d * 2)
        out = cl.Buffer(self.context, FLAGS.READ_WRITE, heads * q_length * d * 2)
        q, k, v = buffers
        first = pack(self.queue, (d, padded, heads), None, k, packed, np.int32(kv_length))
        size = ((q_length + rows - 1) // rows * 16, heads)
        lengths = np.int32(q_length), np.int32(kv_length)
        scale = np.float32(math.log2(math.e) / math.sqrt(d))
        last = attention(
            self.queue, size, (16, 1), q, packed, v, out, *lengths, scale, wait_for=[first]
        )
        return out, (first, last)

    def __call__(self, q, k, v, causal=False):
        assert q.dtype == k.dtype == v.dtype == torch.float16 and q.shape[-1] in (64, 128)
        assert k.shape == v.shape == (*q.shape[:2], k.shape[2], q.shape[3]) and k.shape[2] > 0
        buffers = self.upload(q, k, v)
        out, (first, last) = self.launch(buffers, q.shape, k.shape[2], causal)
        result = np.empty(q.shape, dtype=np.float16)
        flat, step = result.reshape(-1), PIECE // 2
        for i in range(0, flat.size, step):
            cl.enqueue_copy(self.queue, flat[i : i + step], out, src_offset=i * 2).wait()
        self.seconds = (last.profile.end - first.profile.start) * 1e-9
        return torch.from_numpy(result)


def spilled(kernel, device):
    """Bytes per thread that didn't fit in registers and went to memory. pyopencl doesn't know this
    question, so it goes to the OpenCL library that pyopencl has loaded. None if there is no answer."""
    loaded = [x.split()[-1] for x in open("/proc/self/maps") if "libOpenCL" in x]
    if not loaded:
        return None
    answer, pointer = ctypes.c_uint64(), ctypes.c_void_p
    ask = ctypes.CDLL(loaded[0]).clGetKernelWorkGroupInfo
    code = ask(
        pointer(kernel.int_ptr),
        pointer(device.int_ptr),
        0x4109,  # CL_KERNEL_SPILL_MEM_SIZE_INTEL
        ctypes.c_size_t(8),
        ctypes.byref(answer),
        None,
    )
    return None if code else answer.value


if __name__ == "__main__":  # only compile, to see the compiler's errors
    kernel = Kernel(Path(sys.argv[1]))
    for d, causal in itertools.product((64, 128), (False, True)):
        rows, pack, attention = kernel.program(d, causal)
        if "--report" in sys.argv:
            what = f"{d} channels, {'causal' if causal else 'no mask'}, {rows} rows per group"
            sizes = (spilled(k, kernel.device) for k in (pack, attention))
            print(f"{what}: bytes per thread that didn't fit in registers:", end=" ")
            print("pack {}, attention {}".format(*sizes))
