"""Checks that agents never hear about, run by the loop on every new best kernel. They mix what
the visible tests try one at a time, with other seeds and sizes."""

import random

import pytest
import torch

from attention.implementations import DEVICE, TYPES
from attention.reference import errors, reference
from tests.test_attention import check, make


@pytest.mark.parametrize("dtype", TYPES)
@pytest.mark.parametrize("number", range(24))
def test_random_mixtures(run, number, dtype):
    r = random.Random(2000 + number)
    torch.manual_seed(2000 + number)
    batch, heads, d = r.choice([1, 2, 3]), r.choice([1, 3, 5, 11]), r.choice([64, 128])
    causal, q_length = r.random() < 0.5, round(2 ** r.uniform(0, 11))
    kv_length = q_length if r.random() < 0.5 else round(2 ** r.uniform(0, 11))
    size = r.choice([0.01, 1.0, 3.0])
    q, k, v = make(batch, heads, q_length, kv_length, d, TYPES[dtype], size)
    if r.random() < 0.3:  # the row maximum keeps moving, in one head only
        ramp = torch.linspace(-5, 5, kv_length, device=DEVICE)[:, None]
        q[:, -1] = (q[:, -1].float() * 0.1 + 1).to(q.dtype)
        k[:, -1] = (k[:, -1].float() * 0.1 + ramp).to(k.dtype)
    if r.random() < 0.3:
        k[:] = k[:, :, :1].clone()  # every token has the same key
    if r.random() < 0.3:
        v[:, :, :, r.randrange(d)] = 0
    if r.random() < 0.3:
        v *= 50
    if causal and q_length != kv_length:  # PyTorch's Flash kernel, our yardstick, refuses these
        typical, _ = errors(run(q, k, v, causal), reference(q, k, v, causal))
        assert typical < 0.005
    else:
        check(run, q, k, v, causal)


@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("length", [31, 33, 47, 81, 95, 161, 321, 1025, 3001])
def test_other_odd_lengths(run, length, d):
    """Around multiples of 16 and 32, for both head sizes: the last block of rows and of keys."""
    check(run, *make(1, 3, length, length, d), True)
    check(run, *make(1, 3, length, length, d), False)


@pytest.mark.parametrize("where", [15, 16, 31, 32, 63, 500, 1198])
@pytest.mark.parametrize("causal", [False, True])
def test_one_late_spike(run, where, causal):
    """One key scores far higher than all before it, at the edge of a block or in the middle."""
    q, k, v = make(1, 2, 1199, 1199, 128)
    q = (q.float() * 0.1 + 1).to(q.dtype)
    k = (k.float() * 0.1).to(k.dtype)
    k[:, :, where] = 7
    check(run, q, k, v, causal)


def test_heads_do_not_mix(run):
    """Each head alone gives the same answer as all of them together."""
    q, k, v = make(1, 7, 333, 459, 64)
    together = run(q, k, v, False)
    for h in range(7):
        alone = run(
            q[:, h : h + 1].clone(), k[:, h : h + 1].clone(), v[:, h : h + 1].clone(), False
        )
        assert torch.equal(alone, together[:, h : h + 1])
