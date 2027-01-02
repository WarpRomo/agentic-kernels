"""Every implementation as a function (q, k, v, gate, beta, state) -> (out, final state)."""

import ctypes
import os
import sys
from pathlib import Path

import torch

from gdn.build import ROOT, build, device_arch
from gdn.reference import reference

KERNELS = ROOT / "kernels" / "nvidia"
CHUNK = 32  # as in the kernels


def default_workspace(batch, tokens, heads):
    """Bytes for the results of step 1. A kernel that needs another amount can say so with
    extern "C" size_t workspace_bytes(int batch, int tokens, int heads)."""
    chunks = (tokens + CHUNK - 1) // CHUNK
    return batch * heads * chunks * (4 * CHUNK * CHUNK + 4 * CHUNK)


def compiled(source: Path, defines=()):
    library = None

    def run(q, k, v, gate, beta, state=None, use_qk_l2norm_in_kernel=False):
        nonlocal library
        if library is None:
            library = ctypes.CDLL(str(build(source, device_arch(), defines)))
        batch, tokens, heads, d = v.shape
        key_heads, name, more = q.shape[2], "", ()
        if use_qk_l2norm_in_kernel or key_heads != heads:  # the way a model calls it
            name, more = "_in_a_model", (key_heads, int(use_qk_l2norm_in_kernel))
        function = getattr(library, f"gated_deltanet{name}")
        workspace = getattr(library, f"workspace_bytes{name}", default_workspace)
        if workspace is not default_workspace:
            workspace.argtypes, workspace.restype = [ctypes.c_int] * 3, ctypes.c_size_t
        function.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_int] * (3 + len(more))
        function.argtypes += [ctypes.c_float, ctypes.c_void_p]
        assert q.shape == k.shape == (batch, tokens, key_heads, d) and d == 128
        assert heads % key_heads == 0
        assert q.dtype == k.dtype == v.dtype == beta.dtype == torch.bfloat16
        assert gate.dtype == torch.float32 and gate.shape == beta.shape == (batch, tokens, heads)
        q, k, v, gate, beta = (x.contiguous() for x in (q, k, v, gate, beta))
        state = None if state is None else state.float().contiguous()
        out = torch.empty_like(v)
        final = torch.empty(batch, heads, d, d, device=v.device)
        size = workspace(batch, tokens, heads)
        prepared = torch.empty(size, dtype=torch.uint8, device=v.device)
        pointers = (q, k, v, gate, beta, state, out, final, prepared)
        code = function(
            *(None if x is None else x.data_ptr() for x in pointers),
            *(batch, tokens, heads, *more, d**-0.5, torch.cuda.current_stream().cuda_stream),
        )
        if code:
            raise RuntimeError(f"CUDA error {code}")
        return out, final

    run.source = source
    return run


def package(q, k, v, gate, beta, state=None, **more):
    """Our kernel the way a PyTorch user calls it, through agentic_kernels/."""
    if str(ROOT.parent) not in sys.path:
        sys.path.insert(0, str(ROOT.parent))
    from agentic_kernels import gated_deltanet

    return gated_deltanet(q, k, v, gate, beta, initial_state=state, output_final_state=True, **more)


def package_npu(q, k, v, gate, beta, state=None, **more):
    """The NPU's graph, called the same way. In a Python on Windows, with CHIP=npu."""
    if str(ROOT.parent) not in sys.path:
        sys.path.insert(0, str(ROOT.parent))
    from agentic_kernels import gated_deltanet_npu as function

    return function(q, k, v, gate, beta, initial_state=state, output_final_state=True, **more)


def fla(q, k, v, gate, beta, state=None, **more):
    """flash-linear-attention's own Triton kernels, without its FlashQLA backend."""
    os.environ["FLA_FLASH_QLA"] = "0"
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    return chunk_gated_delta_rule(
        q, k, v, gate, beta, initial_state=state, output_final_state=True, **more
    )[:2]


def flashqla(q, k, v, gate, beta, state=None, **more):
    """Qwen's FlashQLA, with its default settings."""
    from flash_qla import chunk_gated_delta_rule

    return chunk_gated_delta_rule(
        q, k, v, gate, beta, initial_state=state, output_final_state=True, **more
    )[:2]


IMPLEMENTATIONS = {"naive": reference, "fla": fla, "flashqla": flashqla, "package": package}
IMPLEMENTATIONS["package-npu"] = package_npu
for path in sorted(KERNELS.glob("v*.cu")):
    IMPLEMENTATIONS[path.stem.split("_")[0]] = compiled(path)


def get(name):
    """ "v4" or a path to a kernel. "v4:again" is v4 under a second name, to show the noise."""
    base = name.partition(":")[0]
    if base.endswith(".c"):
        from gdn.npu import Kernel

        return Kernel(base, on_npu=not name.endswith(":rehearsal"))
    if base.endswith(".py"):
        from gdn.graph import Graph

        return Graph(base, "CPU" if name.endswith(":cpu") else "NPU")
    return compiled(Path(base).resolve()) if base.endswith(".cu") else IMPLEMENTATIONS[base]
