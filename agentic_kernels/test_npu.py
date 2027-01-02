"""The NPU's Gated DeltaNet, called from PyTorch. Skipped without an Intel NPU and OpenVINO."""

import sys
from pathlib import Path

import pytest
import torch

from agentic_kernels import gated_deltanet_npu, npu

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gated-deltanet"))
reference = pytest.importorskip("gdn.reference", reason="needs the repo")

try:
    npu.graphs()
    missing = None
except ValueError as problem:
    missing = str(problem)
here = pytest.mark.skipif(missing is not None, reason=missing or "")


def make(batch=1, tokens=130, heads=4, key_heads=None, kind=torch.bfloat16):
    torch.manual_seed(tokens + heads)
    q, k = (torch.randn(batch, tokens, key_heads or heads, 128) for _ in range(2))
    g = torch.nn.functional.logsigmoid(torch.rand(batch, tokens, heads) * 8)
    v, beta = torch.randn(batch, tokens, heads, 128), torch.rand(batch, tokens, heads)
    return [q.to(kind), k.to(kind), v.to(kind), g, beta.to(kind)]


def check(inputs, state=None, limit=0.006):
    q, k, v, g, beta = inputs
    out, final = gated_deltanet_npu(
        *inputs, initial_state=state, output_final_state=True, use_qk_l2norm_in_kernel=True
    )
    right, last = reference.reference(*reference.as_used(q, k, v.shape[2]), v, g, beta, state)
    assert out.dtype == v.dtype and out.shape == v.shape and final.dtype == torch.float32
    assert reference.error(out, right) < limit and reference.error(final, last) < limit


@here
@pytest.mark.parametrize("tokens", [1, 127, 128, 129, 400, 1500])
def test_lengths(tokens):
    check(make(tokens=tokens))


@here
@pytest.mark.parametrize("batch, heads, key_heads", [(1, 1, 1), (3, 5, 5), (2, 32, 16), (5, 8, 2)])
def test_heads_and_texts(batch, heads, key_heads):
    check(make(batch, 200, heads, key_heads), torch.randn(batch, heads, 128, 128))


@here
@pytest.mark.parametrize("kind", npu.KINDS)
def test_number_types(kind):
    check(make(kind=kind))


@here
@pytest.mark.parametrize("size", [1e-30, 1e-4, 1e4, 1e30])
def test_sizes_that_16_bits_cannot_hold(size):
    q, k, v, g, beta = make()
    v *= size
    v[..., 7] *= 1000  # each channel is scaled on its own
    check([q, k, v, g, beta], torch.randn(1, 4, 128, 128) * size)


@here
def test_in_two_parts():
    inputs = make(tokens=300)
    whole, last = gated_deltanet_npu(*inputs, output_final_state=True, use_qk_l2norm_in_kernel=True)
    a, state = gated_deltanet_npu(
        *(x[:, :140] for x in inputs), output_final_state=True, use_qk_l2norm_in_kernel=True
    )
    b, state = gated_deltanet_npu(
        *(x[:, 140:] for x in inputs),
        initial_state=state,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )
    assert reference.error(torch.cat([a, b], 1), whole.double()) < 0.006
    assert reference.error(state, last.double()) < 0.006


def test_says_what_it_cannot_do():
    large = make()
    large[0] = large[0] * 1e6
    with pytest.raises(ValueError, match="too large"):
        gated_deltanet_npu(*large)
    with torch.enable_grad(), pytest.raises(ValueError, match="no gradients"):
        gated_deltanet_npu(*make(), initial_state=torch.zeros(1, 4, 128, 128, requires_grad=True))
    q, k, v, g, beta = make()
    for wrong, said in [
        (dict(q=q[..., :64]), "q, k and v have to be"),
        (dict(g=g[:, :5]), "don't fit together"),
        (dict(k=k.double()), "the inputs have to be"),
        (dict(scale=1.0), "another scale"),
        (dict(cu_seqlens=torch.tensor([0, 130])), "cu_seqlens"),
    ]:
        with pytest.raises(ValueError, match=said):
            gated_deltanet_npu(**{**dict(q=q, k=k, v=v, g=g, beta=beta), **wrong})
    with pytest.raises(ValueError, match="no gradients"):
        gated_deltanet_npu(q, k, v.float().requires_grad_(), g, beta)
