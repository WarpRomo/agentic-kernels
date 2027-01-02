"""Gated DeltaNet on an Intel NPU, called with ordinary tensors on the CPU."""

import importlib.util
import math
import threading
from functools import cache

import torch

from agentic_kernels.deltanet import CANNOT, D, shapes
from agentic_kernels.library import FILES

GRAPH = "gated-deltanet/kernels/npu-graph/v1_blocks.py"
KINDS = (torch.float16, torch.bfloat16, torch.float32)
lock = threading.Lock()  # a compiled graph has one set of inputs


class Graphs:
    """The graph, compiled once for every number of heads and length it is run with."""

    def __init__(self):
        try:
            import openvino
        except ImportError as problem:
            raise ValueError("gated_deltanet_npu: run pip install openvino first") from problem
        self.openvino, self.core, self.made = openvino, openvino.Core(), {}
        if "NPU" not in self.core.available_devices:
            raise ValueError("gated_deltanet_npu: OpenVINO finds no NPU on this computer")
        spec = importlib.util.spec_from_file_location("agentic_kernels_npu_graph", FILES / GRAPH)
        self.file = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.file)

    def get(self, heads, tokens):
        """The request, with its inputs and outputs as tensors over the same memory."""
        if (heads, tokens) not in self.made:
            from openvino import opset13

            results, given = self.file.build(opset13, heads, tokens)
            graph = self.openvino.Model(results, given)
            request = self.core.compile_model(graph, "NPU", self.file.CONFIG).create_infer_request()
            ins = [torch.from_numpy(request.get_input_tensor(i).data) for i in range(6)]
            outs = [torch.from_numpy(request.get_output_tensor(i).data) for i in range(2)]
            self.made[heads, tokens] = request, ins, outs
        return self.made[heads, tokens]


graphs = cache(Graphs)


def problem(q, k, v, g, beta, initial_state=None):
    """Why our graph can't take these, or None."""
    given = [q, k, v, g, beta] + [initial_state] * (initial_state is not None)
    if any(x.device.type != "cpu" for x in given):
        return "all inputs have to be on the CPU. They are copied to the NPU from there"
    if any(x.dtype not in KINDS for x in given):
        return f"the inputs have to be {', '.join(map(str, KINDS))}"
    if not q.dim() == k.dim() == v.dim() == 4 or not q.shape[-1] == k.shape[-1] == v.shape[-1] == D:
        return f"q, k and v have to be [batch, tokens, heads, {D}]. The shapes are {shapes(q, k, v, g, beta)}"
    batch, tokens, heads, _ = v.shape
    if q.shape != k.shape or q.shape[:2] != v.shape[:2] or not g.shape == beta.shape == v.shape[:3]:
        return f"the shapes don't fit together: {shapes(q, k, v, g, beta)}"
    if not batch or not tokens or not heads or not q.shape[2] or heads % q.shape[2]:
        return f"v needs as many heads as q and k, or a multiple of that. The shapes are {shapes(q, k, v, g, beta)}"
    if initial_state is not None and initial_state.shape != (batch, heads, D, D):
        return f"initial_state has to be {(batch, heads, D, D)}, not {tuple(initial_state.shape)}"
    return None


def gated_deltanet_npu(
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
    """Like gated_deltanet, but on an Intel NPU. Inputs and answers are on the CPU."""
    for name in CANNOT:
        if others.get(name) is not None and others[name] is not False:
            raise ValueError(f"gated_deltanet_npu: {name} isn't supported")
    if said := problem(q, k, v, g, beta, initial_state):
        raise ValueError(f"gated_deltanet_npu: {said}")
    if torch.is_grad_enabled() and any(
        x.requires_grad for x in (q, k, v, g, beta, initial_state) if x is not None
    ):
        raise ValueError("gated_deltanet_npu: no gradients, so call it under torch.no_grad()")
    if scale is not None and not math.isclose(scale, D**-0.5, rel_tol=1e-6):
        raise ValueError("gated_deltanet_npu: another scale isn't supported")
    with lock, torch.no_grad():
        out, final = run(graphs(), q, k, v, g, beta, initial_state, use_qk_l2norm_in_kernel)
    return out, final if output_final_state else None


def run(graph, q, k, v, g, beta, state, normalize):
    batch, tokens, heads, _ = v.shape
    if normalize:
        q, k = (x.float() for x in (q, k))
        q, k = (x * torch.rsqrt((x * x).sum(-1, keepdim=True) + 1e-6) for x in (q, k))
    if q.shape[2] != heads:  # neighbouring heads of values share one of keys
        q, k = (x.repeat_interleave(heads // x.shape[2], dim=2) for x in (q, k))
    if tokens and any(x.abs().amax() > 65504 for x in (q, k, beta)):
        raise ValueError(
            "gated_deltanet_npu: q, k or beta is above 65,504, too large for this NPU's floats"
        )
    # exp(-1000) is 0 too, and 16 bits can hold it
    g = g.clamp(min=-1000)
    parts = [x.transpose(1, 2).flatten(0, 1) for x in (q, k, v, g[..., None], beta[..., None])]
    state = None if state is None else state.float().flatten(0, 1)
    # The NPU only has 16-bit floats, and turns everything below 0.00006 into 0. Each channel
    # of v has a part of the state and of the answer to itself, and they all grow together. So each channel
    # is brought to a good size first, and its answer back after.
    size = parts[2].abs().amax(1, keepdim=True).float()
    if state is not None:
        size = torch.maximum(size, state.abs().amax(1, keepdim=True))
    size = torch.where((size > 0) & size.isfinite(), size, 1.0)
    power = (size.log2().ceil() - 9).clamp(-120, 120).exp2()
    parts[2] = parts[2].float() / power
    state = None if state is None else state / power
    out = torch.empty(batch * heads, tokens, D)
    final = torch.empty(batch * heads, D, D)
    lengths, most = sorted(graph.file.TOKENS), graph.file.HEADS
    for a in range(0, batch * heads, most):
        b, t = min(a + most, batch * heads), 0
        now = None if state is None else state[a:b]
        while t < tokens:
            fits = [n for n in lengths if n <= tokens - t] or lengths[:1]
            n = min(fits[-1], tokens - t)
            request, ins, outs = graph.get(b - a, fits[-1])
            for to, x in zip(ins, parts):
                to[:, :n] = x[a:b, t : t + n]
                to[:, n:] = 0  # a token of zeros changes nothing
            ins[5].zero_() if now is None else ins[5].copy_(now)
            request.infer()
            out[a:b, t : t + n] = outs[0][:, :n]
            now, t = outs[1], t + n
        final[a:b] = now
    out = (out * power).unflatten(0, (batch, heads)).transpose(1, 2)
    return out.to(v.dtype).contiguous(), (final * power).unflatten(0, (batch, heads))
