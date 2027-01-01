"""Flash Attention, on a CPU or an Intel GPU. Each has its own kernel."""

import ctypes
import math
import sys
import threading

import torch

from agentic_kernels import intel
from agentic_kernels.library import load

RUNS_HERE = sys.platform == "linux" and torch.backends.cpu.get_cpu_capability() in (
    "AVX2",
    "AVX512",
)


def problem(q, k, v):
    """Why our kernel can't take these, or None. Looks at shapes, types and the device only."""
    if not q.device == k.device == v.device or q.device.type not in ("cpu", "xpu"):
        return "query, key and value have to be on the CPU, or all on the same Intel GPU (xpu)"
    if q.device.type == "xpu" and not intel.RUNS_HERE:
        return "the kernel needs Linux (or WSL)"
    if q.device.type == "cpu" and not RUNS_HERE:
        return "the kernel needs Linux (or WSL) and a processor with AVX2"
    return wrong_shape_or_type(q, k, v)


def wrong_shape_or_type(q, k, v):
    types = [torch.float16] if q.device.type == "xpu" else [torch.float16, torch.bfloat16]
    if not q.dtype == k.dtype == v.dtype or q.dtype not in types:
        kinds = f"{q.dtype}, {k.dtype}, {v.dtype}"
        return (
            f"query, key and value have to be all {' or all '.join(map(str, types))}, not {kinds}"
        )
    if min(q.dim(), k.dim(), v.dim()) < 2 or q.shape[-1] not in (64, 128):
        return "the last dimension (channels per head) has to be 64 or 128"
    if k.shape != v.shape or k.shape[:-2] != q.shape[:-2] or k.shape[-1] != q.shape[-1]:
        shapes = f"{tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}"
        return f"the shapes don't fit together: {shapes}"
    if k.shape[-2] == 0:
        return "there has to be at least one key"
    return None


def flash_attention_fits(query, key, value, is_causal=False):
    """Can flash_attention take these? Looks at shapes, types and the device only, so it also works
    while compiling a model. The kernel can do both values of is_causal."""
    return problem(query, key, value) is None


KEEP = 64 << 20  # bytes per thread
kept = threading.local()


def in_order(tensors):
    """The same values without gaps, which is what the kernel reads. A model's q, k and v usually
    have to be copied for that. The copies use the same memory in every call, because memory fresh
    from the system can cost more time than a short run takes."""
    size = sum(x.numel() for x in tensors if not x.is_contiguous())
    if size * 2 > KEEP:
        return [x.contiguous() for x in tensors]
    if size and (getattr(kept, "memory", None) is None or kept.memory.numel() < size):
        with torch.inference_mode(False):  # so that it can be used again outside of that mode
            kept.memory = torch.empty(size, dtype=torch.float16)
    found, used = [], 0
    for x in tensors:
        if not x.is_contiguous():
            x = kept.memory[used : used + x.numel()].view(x.dtype).view(x.shape).copy_(x)
            used += x.numel()
        found.append(x)
    return found


@torch.library.custom_op("agentic_kernels::flash_attention", mutates_args=())
def operator(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, is_causal: bool) -> torch.Tensor:
    if said := problem(q, k, v):
        raise ValueError(f"flash_attention: {said}")
    out = torch.empty_like(q, memory_format=torch.contiguous_format)
    if not out.numel():
        return out
    if q.device.type == "xpu":
        return intel.attention(q, k, v, is_causal)
    q, k, v = in_order((q, k, v))
    defines = ("BF16",) if q.dtype == torch.bfloat16 else ()
    function = load("flash-attention", "cpu/v1_agents.cpp", "cpu", defines).attention
    function.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 6
    sizes = math.prod(q.shape[:-2]), q.shape[-2], k.shape[-2], q.shape[-1]
    pointers = (x.data_ptr() for x in (q, k, v, out))
    if code := function(*pointers, *sizes, int(is_causal), torch.get_num_threads()):
        raise RuntimeError(f"flash_attention: the kernel returned {code}")
    return out


@operator.register_fake
def _(q, k, v, is_causal):
    if said := wrong_shape_or_type(q, k, v):
        raise ValueError(f"flash_attention: {said}")
    return torch.empty_like(q, memory_format=torch.contiguous_format)


def flash_attention(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None):
    """Like torch.nn.functional.scaled_dot_product_attention, with our kernel.

    What the kernel can't do raises a ValueError. It never goes to PyTorch's own instead.
    """
    if attn_mask is not None:
        raise ValueError("flash_attention: no masks, except is_causal=True")
    if dropout_p:
        raise ValueError("flash_attention: no dropout")
    if said := problem(query, key, value):
        raise ValueError(f"flash_attention: {said}")
    if scale is not None and not math.isclose(scale, query.shape[-1] ** -0.5, rel_tol=1e-6):
        raise ValueError("flash_attention: no other scale than 1 / sqrt(channels)")
    if torch.is_grad_enabled() and any(x.requires_grad for x in (query, key, value)):
        raise ValueError(
            "flash_attention: no gradients, so it can't train a model. To use one, call it under "
            "torch.no_grad() or torch.inference_mode()"
        )
    return operator(query, key, value, bool(is_causal))
