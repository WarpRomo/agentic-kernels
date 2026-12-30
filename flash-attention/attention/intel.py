"""Run a kernel from kernels/intel/ on an Intel GPU, through OpenCL.

Takes and returns ordinary CPU tensors. `run.seconds` holds the time the GPU spent on the last
call, packing included and copies to and from the CPU excluded.
"""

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
        # A kernel can set its own default with a line like "// ROWS 64:7 128:5".
        line = re.search(r"// ROWS 64:(\d+) 128:(\d+)", self.source)
        self.default = {64: int(line[1]), 128: int(line[2])} if line else {64: 7, 128: 5}
        self.device = find_device()
        self.context = cl.Context([self.device])
        profiling = cl.command_queue_properties.PROFILING_ENABLE
        self.queue = cl.CommandQueue(self.context, properties=profiling)
        self.programs = {}
        self.seconds = None

    def program(self, d, causal):
        if (d, causal) not in self.programs:
            rows = self.rows or self.default[d]  # measured, see LOG.md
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
        buffers = self.upload(q, k, v)
        out, (first, last) = self.launch(buffers, q.shape, k.shape[2], causal)
        result = np.empty(q.shape, dtype=np.float16)
        flat, step = result.reshape(-1), PIECE // 2
        for i in range(0, flat.size, step):
            cl.enqueue_copy(self.queue, flat[i : i + step], out, src_offset=i * 2).wait()
        self.seconds = (last.profile.end - first.profile.start) * 1e-9
        return torch.from_numpy(result)


if __name__ == "__main__":  # only compile, to see the compiler's errors
    kernel = Kernel(Path(sys.argv[1]))
    for d, causal in itertools.product((64, 128), (False, True)):
        kernel.program(d, causal)
