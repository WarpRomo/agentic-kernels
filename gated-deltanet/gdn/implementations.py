"""Every implementation as a function (q, k, v, gate, beta, state) -> (out, final state)."""

import ctypes
import os
from pathlib import Path

import torch

from gdn.build import ROOT, build, device_arch
from gdn.reference import reference

KERNELS = ROOT / "kernels" / "nvidia"
CHUNK = 32  # as in the kernels


def compiled(source: Path, defines=()):
    function = None

    def run(q, k, v, gate, beta, state=None):
        nonlocal function
        if function is None:
            function = ctypes.CDLL(str(build(source, device_arch(), defines))).gated_deltanet
            function.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_int] * 3
            function.argtypes += [ctypes.c_float, ctypes.c_void_p]
        batch, tokens, heads, d = v.shape
        assert q.shape == k.shape == v.shape and d == 128
        assert q.dtype == k.dtype == v.dtype == beta.dtype == torch.bfloat16
        assert gate.dtype == torch.float32 and gate.shape == beta.shape == (batch, tokens, heads)
        q, k, v, gate, beta = (x.contiguous() for x in (q, k, v, gate, beta))
        state = None if state is None else state.float().contiguous()
        out = torch.empty_like(v)
        final = torch.empty(batch, heads, d, d, device=v.device)
        chunks = (tokens + CHUNK - 1) // CHUNK
        size = batch * heads * chunks * (4 * CHUNK * CHUNK + 4 * CHUNK)  # bytes, enough for all
        prepared = torch.empty(size, dtype=torch.uint8, device=v.device)
        pointers = (q, k, v, gate, beta, state, out, final, prepared)
        code = function(
            *(None if x is None else x.data_ptr() for x in pointers),
            *(batch, tokens, heads, d**-0.5, torch.cuda.current_stream().cuda_stream),
        )
        if code:
            raise RuntimeError(f"CUDA error {code}")
        return out, final

    return run


def fla(q, k, v, gate, beta, state=None):
    """flash-linear-attention's own Triton kernels, without its FlashQLA backend."""
    os.environ["FLA_FLASH_QLA"] = "0"
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    return chunk_gated_delta_rule(
        q, k, v, gate, beta, initial_state=state, output_final_state=True
    )[:2]


def flashqla(q, k, v, gate, beta, state=None):
    """Qwen's FlashQLA, with its default settings."""
    from flash_qla import chunk_gated_delta_rule

    return chunk_gated_delta_rule(
        q, k, v, gate, beta, initial_state=state, output_final_state=True
    )[:2]


IMPLEMENTATIONS = {"naive": reference, "fla": fla, "flashqla": flashqla}
for path in sorted(KERNELS.glob("v*.cu")):
    IMPLEMENTATIONS[path.stem.split("_")[0]] = compiled(path)
