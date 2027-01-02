"""Every implementation behind one signature: f(logits, k, p) masks logits in place.

logits: [rows, vocab] float32 on the GPU. k: [rows] int32 or None. p: [rows] float32 or
None. Tests and benchmarks only go through this table, so all are called the same way.
"""

import ctypes
import functools
import importlib.util
import sys
import types

import torch

from topk_topp.build import ROOT, build, device_arch


@functools.cache
def _library(name: str, defines=()):
    source = next((ROOT / "kernels" / "nvidia").glob(f"{name}.*"))
    function = ctypes.CDLL(str(build(source, device_arch(), defines))).topk_topp
    pointer = ctypes.c_void_p
    function.argtypes = [pointer] * 3 + [ctypes.c_int] * 2 + [ctypes.c_int64, pointer]
    function.restype = ctypes.c_int
    return function


def native(name: str, defines=()):
    """A kernel from kernels/nvidia/."""

    def run(logits, k, p):
        assert logits.dtype == torch.float32 and logits.stride(1) == 1
        assert k is None or (k.dtype == torch.int32 and k.is_contiguous())
        assert p is None or (p.dtype == torch.float32 and p.is_contiguous())
        if (k is None and p is None) or logits.shape[0] == 0:
            return logits
        error = _library(name, defines)(
            logits.data_ptr(),
            None if k is None else k.data_ptr(),
            None if p is None else p.data_ptr(),
            *logits.shape,
            logits.stride(0),
            torch.cuda.current_stream().cuda_stream,
        )
        if error:
            raise RuntimeError(f"{name} failed to launch: error {error}")
        return logits

    return run


@functools.cache
def _vllm_module():
    """vLLM's kernel file, unmodified. It imports a few vLLM helpers (which platform this
    is, and startup warmup), so stand-ins for those are in place while it loads."""
    import triton
    import triton.language as tl

    is_rocm = bool(torch.version.hip)
    platform = types.SimpleNamespace(
        is_rocm=lambda: is_rocm, is_cuda=lambda: not is_rocm, device_type="cuda"
    )
    stand_ins = {
        "vllm": {},
        "vllm.platforms": {"current_platform": platform},
        "vllm.triton_utils": {"HAS_TRITON": True, "tl": tl, "triton": triton},
        "vllm.model_executor": {},
        "vllm.model_executor.warmup": {},
        "vllm.model_executor.warmup.jit_warmup_triton_helper": {
            "DispatchSpec": tuple,
            "TritonWarmupTensor": object,
            "triton_kernel_dispatcher_with_warmup": lambda **_: lambda f: f,
        },
    }
    saved = {name: sys.modules.get(name) for name in stand_ins}
    try:
        for name, values in stand_ins.items():
            sys.modules[name] = types.ModuleType(name)
            sys.modules[name].__dict__.update(values)
        path = ROOT / "baselines" / "vllm_triton" / "topk_topp_triton.py"
        spec = importlib.util.spec_from_file_location("vllm_topk_topp_triton", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    finally:
        for name, old in saved.items():
            sys.modules.pop(name, None)
            if old is not None:
                sys.modules[name] = old
    return module


def vllm_triton(logits, k, p):
    """vLLM's own kernel. On NVIDIA, vLLM uses FlashInfer's sampler where it can, and this one otherwise."""
    return _vllm_module().apply_top_k_top_p_triton(logits, k, p)


def pytorch_sort(logits, k, p):
    """The simple way: sort the whole row. vLLM's fallback on untested GPUs."""
    if k is None and p is None:
        return logits
    values, order = logits.sort(dim=-1, descending=True, stable=True)
    ranks = torch.arange(logits.shape[1], device=logits.device)
    if k is not None:
        values.masked_fill_(ranks >= k[:, None], float("-inf"))
    if p is not None:
        probs = values.softmax(-1)
        drop = (probs.cumsum(-1) - probs >= p[:, None]) & (p[:, None] < 1)
        drop[:, 0] = False
        values.masked_fill_(drop, float("-inf"))
    return logits.scatter_(-1, order, values)


IMPLEMENTATIONS = {
    "v0": native("v0_radix"),
    "v1": native("v1_one_read"),
    "v2": native("v2_skip_reads"),
    "vllm": vllm_triton,
    "pytorch": pytorch_sort,
}


def get(name):
    """Look up "v1". Two ways to vary it:
    "v1:again" is the same kernel under another name, which shows the timing noise.
    "v1:CACHE=16" compiles it with -DTUNE_CACHE=16."""
    base, _, options = name.partition(":")
    if "=" not in options:
        return IMPLEMENTATIONS[base]
    source = next((ROOT / "kernels" / "nvidia").glob(f"{base}_*"))
    return native(source.stem, tuple(f"TUNE_{x}" for x in options.split(",")))
