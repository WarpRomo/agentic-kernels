"""Gated DeltaNet on an NVIDIA GPU, with the arguments of flash-linear-attention's function."""

import ctypes
import math
from functools import cache
from typing import Optional, Tuple

import torch

from agentic_kernels.library import load

D = 128
MOST_HEADS_FOR_V6 = 48  # over all texts of a batch. See kernel_for
# What flash-linear-attention can also do and this kernel can't. Each changes the answer or what comes back.
# Everything else is ignored, as it is there: models pass on options that are meant for other parts.
CANNOT = """cu_seqlens cu_seqlens_cpu chunk_indices cp_context return_intermediate_states use_graph
max_num_seqs state_v_first transpose_state_layout use_gate_in_kernel A_log dt_bias head_first
use_beta_sigmoid_in_kernel allow_neg_eigval""".split()


def problem(q, k, v, g, beta, initial_state=None):
    """Why our kernel can't take these, or None. Looks at shapes, types and the device only."""
    given = [q, k, v, g, beta] + [initial_state] * (initial_state is not None)
    if q.device.type != "cuda" or any(x.device != q.device for x in given):
        return "all inputs have to be on the same NVIDIA GPU"
    return wrong_shape_or_type(q, k, v, g, beta, initial_state)


def shapes(*tensors):
    return ", ".join(str(tuple(x.shape)) for x in tensors)


def wrong_shape_or_type(q, k, v, g, beta, initial_state=None):
    kinds = [x.dtype for x in (q, k, v, beta)]
    if any(x != torch.bfloat16 for x in kinds):
        return f"q, k, v and beta have to be torch.bfloat16, not {', '.join(map(str, kinds))}"
    if g.dtype != torch.float32:
        return f"g has to be torch.float32, not {g.dtype}"
    if initial_state is not None and not initial_state.is_floating_point():
        return f"initial_state can't be {initial_state.dtype}"
    if not q.dim() == k.dim() == v.dim() == 4 or not q.shape[-1] == k.shape[-1] == v.shape[-1] == D:
        return f"q, k and v have to be [batch, tokens, heads, {D}]. The shapes are {shapes(q, k, v, g, beta)}"
    batch, tokens, heads, _ = v.shape
    if q.shape != k.shape or q.shape[:2] != v.shape[:2] or not g.shape == beta.shape == v.shape[:3]:
        return f"the shapes don't fit together: {shapes(q, k, v, g, beta)}"
    if not batch or not heads or not q.shape[2] or heads % q.shape[2]:
        return f"v needs as many heads as q and k, or a multiple of that. The shapes are {shapes(q, k, v, g, beta)}"
    if initial_state is not None and initial_state.shape != (batch, heads, D, D):
        return f"initial_state has to be {(batch, heads, D, D)}, not {tuple(initial_state.shape)}"
    return None


def gated_deltanet_fits(q, k, v, g, beta, initial_state=None):
    """Can gated_deltanet take these? Looks at shapes, types and the device only, so it also works
    while compiling a model."""
    return problem(q, k, v, g, beta, initial_state) is None


@cache
def arch(device):
    about = torch.cuda.get_device_properties(device)
    if torch.version.hip or about.major < 8:
        raise ValueError("gated_deltanet: the kernel needs an NVIDIA GPU from 2020 or later")
    return f"sm_{about.major}{about.minor}"


def kernel_for(batch, heads):
    """v6 does two steps at once, which pays as long as a few heads leave parts of the GPU idle. On an
    RTX 5060 Laptop it was up to 1.3x as fast as v5 with 32 heads in all, and up to 15% slower with 64."""
    return "v6_one_launch.cu" if batch * heads <= MOST_HEADS_FOR_V6 else "v5_agent_loop.cu"


@torch.library.custom_op("agentic_kernels::gated_deltanet", mutates_args=())
def operator(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    normalize: bool,
    initial_state: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if said := problem(q, k, v, g, beta, initial_state):
        raise ValueError(f"gated_deltanet: {said}")
    batch, tokens, heads, d = v.shape
    state = None if initial_state is None else initial_state.float().contiguous()
    out = torch.empty_like(v, memory_format=torch.contiguous_format)
    if not tokens:
        final = torch.zeros(batch, heads, d, d, device=v.device) if state is None else state.clone()
        return out, final
    final = torch.empty(batch, heads, d, d, device=v.device)
    # The kernel adds up gates, and can't take infinity away from infinity. exp(-1000) is 0 too.
    g = g.clamp(min=-1000)
    q, k, v, g, beta = (x.contiguous() for x in (q, k, v, g, beta))
    # It copies 16 bytes at a time. A slice of a larger tensor can start anywhere.
    q, k, v, g, beta = (x.clone() if x.data_ptr() % 16 else x for x in (q, k, v, g, beta))
    state = state.clone() if state is not None and state.data_ptr() % 16 else state
    library = load("gated-deltanet", f"nvidia/{kernel_for(batch, heads)}", arch(v.device))
    # The kernel has a second way for keys of any length and for shared heads. It's a little slower.
    way, more = "", ()
    if normalize or q.shape[2] != heads:
        way, more = "_in_a_model", (q.shape[2], normalize)
    # Prototypes of our own, because two threads may make the first call at the same time
    size = ctypes.CFUNCTYPE(ctypes.c_size_t, *[ctypes.c_int] * 3)(
        (f"workspace_bytes{way}", library)
    )
    kinds = [ctypes.c_void_p] * 9 + [ctypes.c_int] * (3 + len(more))
    kinds += [ctypes.c_float, ctypes.c_void_p]
    function = ctypes.CFUNCTYPE(ctypes.c_int, *kinds)((f"gated_deltanet{way}", library))
    with torch.cuda.device(v.device):
        memory = torch.empty(size(batch, tokens, heads), dtype=torch.uint8, device=v.device)
        code = function(
            *(None if x is None else x.data_ptr() for x in (q, k, v, g, beta, state)),
            *(x.data_ptr() for x in (out, final, memory)),
            *(batch, tokens, heads, *more, scale, torch.cuda.current_stream().cuda_stream),
        )
    if code:
        raise RuntimeError(f"gated_deltanet: CUDA error {code}")
    return out, final


@operator.register_fake
def _(q, k, v, g, beta, scale, normalize, initial_state=None):
    if said := wrong_shape_or_type(q, k, v, g, beta, initial_state):
        raise ValueError(f"gated_deltanet: {said}")
    batch, _, heads, d = v.shape
    out = torch.empty_like(v, memory_format=torch.contiguous_format)
    return out, v.new_empty((batch, heads, d, d), dtype=torch.float32)


def gated_deltanet(
    q,
    k,
    v,
    g,
    beta,
    scale=None,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
    **others,
):
    """Like fla.ops.gated_delta_rule.chunk_gated_delta_rule, with our kernel.

    What the kernel can't do raises a ValueError. It never goes to another kernel instead.
    """
    for name in CANNOT:
        if others.get(name) is not None and others[name] is not False:
            raise ValueError(f"gated_deltanet: {name} isn't supported")
    if said := problem(q, k, v, g, beta, initial_state):
        raise ValueError(f"gated_deltanet: {said}")
    given = (q, k, v, g, beta) + (() if initial_state is None else (initial_state,))
    if torch.is_grad_enabled() and any(x.requires_grad for x in given):
        raise ValueError(
            "gated_deltanet: no gradients, so it can't train a model. To use one, call it under "
            "torch.no_grad() or torch.inference_mode()"
        )
    scale = 1 / math.sqrt(D) if scale is None else float(scale)
    out, final = operator(q, k, v, g, beta, scale, bool(use_qk_l2norm_in_kernel), initial_state)
    return out, final if output_final_state else None
