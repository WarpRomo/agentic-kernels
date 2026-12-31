"""Race the Intel GPU kernels against PyTorch on an Intel GPU.

Same method as bench.py: random turns, warm-up first, everything checked against the 64-bit
answer. Times come from the GPU's own clock, without copies to or from the CPU. For our kernels
that includes packing K.
"""

from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from attention import intel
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


def make(name, inputs, causal):
    return (pytorch if name in BACKENDS else ours)(name, inputs, causal)


if __name__ == "__main__":
    device = intel.find_device()
    about = {"gpu": device.name, "driver": device.driver_version}
    race(make, about, ["naive", "pytorch-onednn", "v3"], __doc__)
