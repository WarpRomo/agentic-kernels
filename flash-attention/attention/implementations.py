"""Every implementation as a function (q, k, v, causal) -> out."""

import ctypes
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from attention.build import ROOT, build, device_arch

KERNELS = ROOT / "kernels" / "nvidia"


def compiled(source: Path, defines=()):
    function = None

    def run(q, k, v, causal=False):
        nonlocal function
        if function is None:
            function = ctypes.CDLL(str(build(source, device_arch(), defines))).attention
            function.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 6
            function.argtypes += [ctypes.c_void_p]
        batch, heads, q_length, d = q.shape
        kv_length = k.shape[2]
        assert k.shape == v.shape == (batch, heads, kv_length, d) and d in (64, 128)
        assert kv_length > 0
        assert q.dtype == k.dtype == v.dtype and q.dtype in (torch.bfloat16, torch.float16)
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        out = torch.empty_like(q)
        code = function(
            *(x.data_ptr() for x in (q, k, v, out)),
            *(batch * heads, q_length, kv_length, d, q.dtype == torch.bfloat16, causal),
            torch.cuda.current_stream().cuda_stream,
        )
        if code:
            raise RuntimeError(f"CUDA error {code}")
        return out

    return run


def pytorch(backend):
    def run(q, k, v, causal=False):
        with sdpa_kernel(backend):
            return F.scaled_dot_product_attention(q, k, v, is_causal=causal)

    return run


def pytorch_intel(backend):
    """PyTorch on an Intel GPU. Copies the inputs over and the result back."""

    def run(q, k, v, causal=False):
        with sdpa_kernel(backend):
            q, k, v = (x.to("xpu") for x in (q, k, v))
            return F.scaled_dot_product_attention(q, k, v, is_causal=causal).cpu()

    return run


def package(q, k, v, causal=False):
    """Our kernel the way a PyTorch user calls it, through agentic_kernels/."""
    if str(ROOT.parent) not in sys.path:
        sys.path.insert(0, str(ROOT.parent))
    from agentic_kernels import flash_attention

    if CHIP != "intel":
        return flash_attention(q, k, v, is_causal=causal)
    q, k, v = (in_pieces(x, "xpu") for x in (q, k, v))
    return in_pieces(flash_attention(q, k, v, is_causal=causal), "cpu")


def in_pieces(x, device):
    """x on another device. Under WSL2, one copy of 32 MB or more crashes the Intel GPU's driver."""
    out = torch.empty(x.shape, dtype=x.dtype, device=device)
    for to, part in zip(out.view(-1).split(1 << 22), x.contiguous().view(-1).split(1 << 22)):
        to.copy_(part)
    return out


def rounded(q, k, v, causal=False):
    """32-bit attention on the CPU, rounded to 16 bits: about as exact as 16-bit output gets."""
    with sdpa_kernel(SDPBackend.MATH):
        out = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal=causal)
    return out.to(q.dtype)


# Which chip to use: nvidia, intel or cpu. Without CHIP it's the first GPU that is there.
CHIP = os.environ.get("CHIP") or ("nvidia" if torch.cuda.is_available() else "intel")

if CHIP == "nvidia":
    DEVICE, TYPES = "cuda", {"bf16": torch.bfloat16, "fp16": torch.float16}
    IMPLEMENTATIONS = {
        "naive": pytorch(SDPBackend.MATH),
        "pytorch-flash": pytorch(SDPBackend.FLASH_ATTENTION),
        "pytorch-cudnn": pytorch(SDPBackend.CUDNN_ATTENTION),
    }
    YARDSTICK = IMPLEMENTATIONS["pytorch-flash"]  # the accuracy to match
    for path in sorted(KERNELS.glob("v*.cu")):
        IMPLEMENTATIONS[path.stem.split("_")[0]] = compiled(path)
elif CHIP == "cpu":
    from attention import cpu

    DEVICE, TYPES = "cpu", {"fp16": torch.float16}
    if os.environ.get("TYPE") == "bf16":  # not every kernel can do it, so it has to be asked for
        TYPES = {"bf16": torch.bfloat16}
    YARDSTICK = rounded
    IMPLEMENTATIONS = {
        path.stem.split("_")[0]: cpu.Kernel(path) for path in sorted(cpu.KERNELS.glob("v*.cpp"))
    }
else:
    from attention import intel

    DEVICE, TYPES = "cpu", {"fp16": torch.float16}  # the kernels copy to the GPU themselves
    YARDSTICK = rounded
    IMPLEMENTATIONS = {
        path.stem.split("_")[0]: intel.Kernel(path) for path in sorted(intel.KERNELS.glob("v*.cl"))
    }
    if torch.xpu.is_available():
        IMPLEMENTATIONS["naive"] = pytorch_intel(SDPBackend.MATH)
        IMPLEMENTATIONS["pytorch-onednn"] = pytorch_intel(SDPBackend.OVERRIDEABLE)


def get(name):
    """Look up "v2", or load a kernel from a path. Two ways to vary a name:
    "v2:again" is the same kernel under another name, which shows the timing noise.
    "v2:N=32,WARPS=8" compiles it with -DTUNE_N=32 -DTUNE_WARPS=8."""
    base, _, options = name.partition(":")
    if base == "package":
        return package
    if base.endswith(".cpp"):
        return cpu.Kernel(Path(base).resolve())
    if base.endswith(".cl"):
        return intel.Kernel(Path(base))
    if base.endswith(".cu"):
        return compiled(Path(base).resolve())
    if "=" not in options:
        return IMPLEMENTATIONS[base]
    source = next(KERNELS.glob(f"{base}_*.cu"))
    return compiled(source, [f"TUNE_{option}" for option in options.split(",")])
