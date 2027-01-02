"""Compare with the exact answer, worked out one token at a time in 64 bits."""

import pytest
import torch

from gdn.inputs import DEVICE, make
from gdn.reference import error, reference

LIMIT = 0.006  # flash-linear-attention's own kernels reach about 0.0035 on these inputs


def random_state(batch, heads):
    return torch.randn(batch, heads, 128, 128, device=DEVICE)


def check(run, inputs, state=None, limit=LIMIT):
    out, final = run(*inputs, state)
    exact_out, exact_final = reference(*inputs, state)
    assert out.shape == exact_out.shape and final.shape == exact_final.shape
    assert out.isfinite().all() and final.isfinite().all()
    assert error(out, exact_out) < limit
    assert error(final, exact_final) < limit


@pytest.mark.parametrize("tokens", [1, 2, 15, 17, 31, 32, 33, 63, 64, 65, 100, 1000])
def test_lengths(run, tokens):
    check(run, make(1, tokens, 2))


@pytest.mark.parametrize("batch, heads", [(1, 1), (3, 5), (2, 32)])
def test_batches_and_heads(run, batch, heads):
    check(run, make(batch, 130, heads), random_state(batch, heads))


@pytest.mark.parametrize("keep", [0.1, 2, 8, 20])
def test_short_and_long_memory(run, keep):
    check(run, make(1, 512, 2, keep=keep), random_state(1, 2))


def test_starting_state(run):
    check(run, make(1, 200, 3), random_state(1, 3))


def test_never_forgets(run):
    q, k, v, gate, beta = make(1, 256, 2)
    check(run, (q, k, v, gate * 0, beta), random_state(1, 2))


def test_sudden_reset(run):
    """One token wipes the memory. exp(-200) is zero in 32 bits."""
    q, k, v, gate, beta = make(1, 256, 2)
    gate[:, 40] = gate[:, 64] = gate[:, 95] = -200
    check(run, (q, k, v, gate, beta), random_state(1, 2))


def test_repeated_key(run):
    """Every token writes to the same place: the hardest case for the correction inside a chunk."""
    q, k, v, gate, beta = make(1, 256, 2)
    k[:] = k[:, :1]
    q[:] = k
    check(run, (q, k, v, gate, torch.ones_like(beta)))


@pytest.mark.parametrize("fade", [0, 1])
def test_similar_keys(run, fade):
    """Every token corrects almost all earlier ones, but not exactly. Numbers inside a chunk can
    then grow very large and cancel, which neither random nor equal keys show. Without fading, this
    is hard in 16 bits: FlashQLA is off by 0.013 here and flash-linear-attention by 0.021. We chose the
    limit of 0.01 for it after we had seen our own kernels' errors."""
    q, k, v, gate, beta = make(1, 256, 2)
    k = torch.nn.functional.normalize(k.float() + 2 * k[:, :1].float(), dim=-1).bfloat16()
    q = torch.nn.functional.normalize(k.float() + 0.3 * q.float(), dim=-1).bfloat16()
    check(
        run,
        (q, k, v, gate * fade, torch.ones_like(beta)),
        random_state(1, 2),
        LIMIT if fade else 0.01,
    )


def test_two_halves_equal_one_pass(run):
    """Stopping and carrying the state on is how a model reads a prompt in pieces."""
    inputs = make(1, 300, 2)
    whole, final = run(*inputs, None)
    first, state = run(*(x[:, :137] for x in inputs), None)
    second, state = run(*(x[:, 137:] for x in inputs), state)
    assert error(torch.cat([first, second], 1), whole.double()) < LIMIT
    assert error(state, final.double()) < LIMIT


def test_no_future(run):
    q, k, v, gate, beta = make(1, 200, 2)
    before, _ = run(q, k, v, gate, beta, None)
    for x in (q, k, v, gate, beta):
        x[:, 77:] = x[:, 77:].flip(1)
    after, _ = run(q, k, v, gate, beta, None)
    assert torch.equal(before[:, :77], after[:, :77])


def test_stays_in_bounds(run):
    """NaNs right after the inputs, where a kernel that reads too far would pick them up."""
    inputs = make(1, 100, 2)
    guarded = []
    for x in inputs:
        padded = torch.full((1, 164, *x.shape[2:]), float("nan"), device=DEVICE, dtype=x.dtype)
        padded[:, :100] = x
        guarded.append(padded[:, :100])
    check(run, guarded)
