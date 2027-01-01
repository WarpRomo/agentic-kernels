"""Race the Intel GPU kernels against PyTorch on an Intel GPU.

Same method as bench.py: random turns, warm-up first, everything checked against the 64-bit
answer. Times come from the GPU's own clock, without copies to or from the CPU. For our kernels
that includes packing K.

`package` is our kernel called from PyTorch, and `pytorch-call` PyTorch's own. Both are timed from
Python, with the whole call, until a value of the answer has been read back. With -model at the end
of a name, the inputs lie in memory the way a model has them, as [batch, length, heads, D] turned
around. Our kernel has to copy those first, on the GPU.
"""

import sys
import time

from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from attention import intel
from attention.build import ROOT
from attention.implementations import in_pieces
from bench.race import race

BACKENDS = {"naive": SDPBackend.MATH, "pytorch-onednn": SDPBackend.OVERRIDEABLE}


def ours(name, inputs, causal):
    base, _, option = name.partition(":")
    source = Path(base) if base.endswith(".cl") else next(intel.KERNELS.glob(f"{base}_*.cl"))
    kernel = intel.Kernel(source, int(option[2:]) if option.startswith("M=") else None)
    buffers = kernel.upload(*inputs)

    def run():
        _, (first, last) = kernel.launch(buffers, inputs[0].shape, inputs[1].shape[2], causal)
        last.wait()
        return (last.profile.end - first.profile.start) * 1e-6

    return run, lambda: kernel(*inputs, causal)


def pytorch(name, inputs, causal):
    inputs = [x.to("xpu") for x in inputs]

    def attention():
        with sdpa_kernel(BACKENDS[name]):
            return F.scaled_dot_product_attention(*inputs, is_causal=causal)

    def run():
        start, end = (torch.xpu.Event(enable_timing=True) for _ in range(2))
        start.record()
        attention()
        end.record()
        end.synchronize()
        return start.elapsed_time(end)

    return run, lambda: attention().cpu()


def called(name, inputs, causal):
    sys.path.append(str(ROOT.parent))
    from agentic_kernels import flash_attention

    inputs = [in_pieces(x, "xpu") for x in inputs]
    if name.endswith("-model"):
        inputs = [x.transpose(1, 2).contiguous().transpose(1, 2) for x in inputs]
    ours = name.startswith("package")
    attention = flash_attention if ours else F.scaled_dot_product_attention

    def run():
        begin = time.perf_counter()
        attention(*inputs, is_causal=causal)[-1, -1, -1, -1].item()
        return (time.perf_counter() - begin) * 1e3

    return run, lambda: in_pieces(attention(*inputs, is_causal=causal), "cpu")


def make(name, inputs, causal):
    if name.startswith(("package", "pytorch-call")):
        return called(name, inputs, causal)
    return (pytorch if name in BACKENDS else ours)(name, inputs, causal)


if __name__ == "__main__":
    device = intel.find_device()
    about = {"gpu": device.name, "driver": device.driver_version}
    race(make, about, ["naive", "pytorch-onednn", "v3"], __doc__)
