"""The same exact check, for inputs the way a model hands them over: keys and queries of any length,
and fewer heads of them than of values."""

import os

import pytest
import torch

from gdn.inputs import DEVICE, make
from gdn.reference import as_used, error, reference
from tests.test_gated_deltanet import LIMIT, random_state

pytestmark = pytest.mark.skipif(
    os.environ.get("CHIP", "nvidia") not in ("nvidia", "npu"), reason="other kernels can't do this"
)


def check(run, inputs, state=None, limit=LIMIT):
    if type(run).__name__ in ("Graph", "Kernel"):
        pytest.skip("the graph alone can't do this, only the function for PyTorch")
    if getattr(getattr(run, "source", None), "stem", "").startswith(("v0", "v1", "v2", "v3", "v4")):
        pytest.skip("older than this way of calling")
    q, k, v, gate, beta = inputs
    out, final = run(*inputs, state, use_qk_l2norm_in_kernel=True)
    exact_out, exact_final = reference(*as_used(q, k, v.shape[2]), v, gate, beta, state)
    assert out.isfinite().all() and final.isfinite().all()
    assert error(out, exact_out) < limit
    assert error(final, exact_final) < limit


def any_length(x, powers=3):
    """Lengths from 10^-powers to 10^powers."""
    return (
        x.float() * 10 ** ((torch.rand(*x.shape[:3], 1, device=DEVICE) * 2 - 1) * powers)
    ).bfloat16()


@pytest.mark.parametrize("batch, heads", [(1, 4), (2, 8), (2, 32)])
@pytest.mark.parametrize("share", [1, 2, 4])
def test_any_length_and_shared_heads(run, batch, heads, share):
    q, k, *rest = make(batch, 130, heads)
    q, k = (any_length(x[:, :, : heads // share]) for x in (q, k))
    check(run, (q, k, *rest), random_state(batch, heads))


def test_a_key_of_zeros_writes_nothing(run):
    q, k, v, gate, beta = make(1, 100, 4)
    k[:, 50], q[:, 60] = 0, 0
    check(run, (q, k, v, gate, beta))


def test_similar_keys_of_any_length(run):
    q, k, v, gate, beta = make(1, 256, 2)
    k = any_length(k.float() + 2 * k[:, :1].float())
    check(run, (q, k, v, gate, torch.ones_like(beta)), random_state(1, 2))
