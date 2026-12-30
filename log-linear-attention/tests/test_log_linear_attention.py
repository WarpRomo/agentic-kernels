"""Compare with the exact answer in 64 bits. The same tests run on every chip."""

import pytest
import torch

from lla.implementations import DEVICE
from lla.inputs import D
from lla.inputs import make as make_inputs
from lla.reference import error, level_table, levels_for, reference

LIMIT = 0.003  # 16-bit inputs with 32-bit sums give about 0.0002


def make(heads, tokens, **options):
    return make_inputs(heads, tokens, device=DEVICE, **options)


def check(run, inputs):
    out = run(*inputs)
    assert out.shape == inputs[0].shape and out.dtype == torch.float16
    assert out.isfinite().all()
    assert error(out, reference(*inputs)) < LIMIT


def with_tables(q, k, v, decay, weight):
    """The other way to work it out: one table per level, token by token."""
    heads, tokens, _ = q.shape
    q, k, v, weight = (x.double() for x in (q, k, v, weight))
    tables = torch.zeros(heads, levels_for(tokens) + 1, D, D, dtype=torch.float64, device=q.device)
    out = torch.empty_like(q)
    for t in range(tokens):
        if t:
            zeros = (t & -t).bit_length() - 1
            tables[:, zeros + 1] = tables[:, : zeros + 1].sum(1)
            tables[:, : zeros + 1] = 0
        tables *= decay[:, t].double().exp()[:, None, None, None]
        tables[:, 0] = k[:, t, :, None] * v[:, t, None]
        used = tables[:, : weight.shape[2]]
        out[:, t] = torch.einsum("hl,hk,hlkv->hv", weight[:, t], q[:, t], used)
    return out


def test_reference_matches_the_tables():
    inputs = make(2, 77)
    assert error(with_tables(*inputs), reference(*inputs)) < 1e-12


def test_levels():
    expected = [[0, 1, 2, 2], [1, 0, 2, 2], [2, 2, 0, 1], [2, 2, 1, 0]]
    assert level_table(4).tolist() == expected
    assert [levels_for(n) for n in (1, 2, 3, 4, 5, 1024, 1025)] == [1, 2, 3, 3, 4, 11, 12]


SIZES = [1, 2, 3, 4, 5, 15, 16, 17, 31, 33, 63, 64, 65, 100, 127, 129, 255, 257, 1000, 1025]


@pytest.mark.parametrize("tokens", SIZES)
def test_lengths(run, tokens):
    check(run, make(2, tokens))


@pytest.mark.parametrize("heads", [1, 3, 40])
def test_heads(run, heads):
    check(run, make(heads, 130))


@pytest.mark.parametrize("keep", [0.1, 2, 20])
def test_short_and_long_memory(run, keep):
    check(run, make(2, 700, keep=keep))


@pytest.mark.parametrize("level", range(11))
def test_one_level_at_a_time(run, level):
    """Only one level counts, so a token that lands in the wrong one shows."""
    q, k, v, decay, weight = make(1, 1024, keep=30)
    only = torch.zeros_like(weight)
    only[..., level] = weight[..., level] + 0.1
    check(run, (q, k, v, decay, only))


def test_never_forgets(run):
    q, k, v, decay, weight = make(2, 1100)
    check(run, (q, k, v, decay * 0, weight))


def test_sudden_reset(run):
    """One token wipes the past. exp(-200) is zero in 32 bits."""
    q, k, v, decay, weight = make(2, 600)
    decay[:, [40, 64, 95, 256, 511]] = -200
    check(run, (q, k, v, decay, weight))


def test_everything_adds_up(run):
    """All keys and values alike and nothing fades: the largest sums there are."""
    q, k, v, decay, weight = make(1, 2048)
    k[:] = q[:, :1]
    q[:] = q[:, :1].clone()
    v[:] = v[:, :1].clone()
    check(run, (q, k, v, decay * 0, weight * 0 + 1))


def test_no_future(run):
    inputs = make(2, 300)
    before = run(*inputs)
    for x in inputs:
        x[:, 177:] = x[:, 177:].flip(1)
    assert torch.equal(before[:, :177], run(*inputs)[:, :177])


def test_stays_in_bounds(run):
    """NaNs right after the inputs, where a kernel that reads too far would pick them up."""
    inputs, guarded = make(1, 100), []
    for x in inputs:
        padded = torch.full((1, 300, *x.shape[2:]), float("nan"), device=DEVICE, dtype=x.dtype)
        padded[:, :100] = x
        guarded.append(padded[:, :100])
    check(run, guarded)


def test_nan_is_not_hidden(run):
    q, k, v, decay, weight = make(1, 200)
    v[0, 50, 7] = float("nan")
    out = run(q, k, v, decay, weight)
    assert out[0, :50].isfinite().all() and out[0, 50:, 7].isnan().all()


def test_same_answer_twice(run):
    inputs = make(5, 900)
    assert torch.equal(run(*inputs), run(*inputs))
