"""Race the Intel GPU kernels against PyTorch on an Intel GPU.

Same method as bench.py: random turns, warm-up first, everything checked against the 64-bit
answer. Times come from the GPU's own clock, without copies to or from the CPU. For our kernels
that includes packing K.

`package` is our kernel called from PyTorch, and `pytorch-call` PyTorch's own. Both are timed from
Python, with the whole call, until a value of the answer has been read back. With -model at the end
of a name, the inputs lie in memory the way a model has them, as [batch, length, heads, D] turned
around. Our kernel has to copy those first, on the GPU.

`openvino` is the attention in Intel's own OpenVINO, on the same GPU in 16 bits (pip install openvino).
Its time is what OpenVINO's profile reports for the steps on the GPU. Only up to 2,048 tokens: we don't
know if it copies more than 32 MB at once, and under WSL2 that crashes the driver.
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


def openvino(inputs, causal):
    import openvino
    from openvino import opset13

    assert max(x.nbytes for x in inputs) < 32e6, "see the top of this file"
    places = [opset13.parameter(list(x.shape), openvino.Type.f16) for x in inputs]
    graph = openvino.Model([opset13.scaled_dot_product_attention(*places, causal=causal)], places)
    exact = {"INFERENCE_PRECISION_HINT": "f16", "PERF_COUNT": True}
    request = openvino.Core().compile_model(graph, "GPU", exact).create_infer_request()
    inputs = [x.contiguous().numpy() for x in inputs]

    def answer():
        return torch.from_numpy(next(iter(request.infer(inputs).values())).copy())

    def run():
        request.infer(inputs)
        return sum(step.real_time.total_seconds() for step in request.profiling_info) * 1e3

    return run, answer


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
    if name == "openvino":
        return openvino(inputs, causal)
    return (pytorch if name in BACKENDS else ours)(name, inputs, causal)


if __name__ == "__main__":
    device = intel.find_device()
    about = {"gpu": device.name, "driver": device.driver_version}
    race(make, about, ["pytorch-onednn", "v3", "v4"], __doc__)
