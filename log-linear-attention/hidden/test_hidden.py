"""Checks that agents never hear about, run by the loop on every new best kernel. They mix what
the visible tests try one at a time, with other seeds and sizes."""

import random

import pytest
import torch
from lla.implementations import DEVICE
from lla.inputs import make
from lla.reference import error, reference

LIMIT = 0.003


def right(run, inputs):
    out = run(*inputs)
    assert out.shape == inputs[0].shape and out.isfinite().all()
    assert error(out, reference(*inputs)) < LIMIT
    return out


@pytest.mark.parametrize("number", range(24))
def test_random_mixtures(run, number):
    r = random.Random(1000 + number)
    heads, tokens = r.choice([1, 2, 5, 7, 12, 21, 33]), round(2 ** r.uniform(0, 11.3))
    q, k, v, decay, weight = make(heads, tokens, r.choice([0.3, 5, 40]), 1000 + number, DEVICE)
    for _ in range(r.randrange(4)):  # resets at any token, also the first and the last
        decay[r.randrange(heads), r.choice([0, tokens - 1, r.randrange(tokens)])] = -200
    if r.random() < 0.3:
        decay[r.randrange(heads)] = 0  # one head never forgets
    if r.random() < 0.3:
        k[:] = k[:, :1]  # every token has the same key
    if r.random() < 0.3:
        weight[:, :, r.randrange(weight.shape[2])] = 0
    if r.random() < 0.3:
        v *= 100
    right(run, (q, k, v, decay, weight))


@pytest.mark.parametrize("tokens", [2047, 2049, 3001, 5000])
def test_long_and_odd(run, tokens):
    q, k, v, decay, weight = make(3, tokens, seed=tokens, device=DEVICE)
    decay[1] = 0  # never forgets, so the oldest tokens still count
    right(run, (q, k, v, decay, weight))


def test_reads_nothing_past_the_inputs(run):
    """NaNs right behind the inputs, where a kernel that reads too far would pick them up."""
    inputs = make(1, 333, seed=5, device=DEVICE)
    guarded = []
    for x in inputs:
        longer = torch.full((1, 400, *x.shape[2:]), float("nan"), dtype=x.dtype, device=x.device)
        longer[:, :333] = x
        guarded.append(longer[:, :333])
    right(run, guarded)


def test_later_tokens_change_nothing_before(run):
    inputs = make(2, 700, seed=6, device=DEVICE)
    before = right(run, inputs)
    changed = [x.clone() for x in inputs]
    for x in changed:
        x[:, 411:] = x[:, 411:].flip(1)
    assert torch.equal(before[:, :411], right(run, changed)[:, :411])


def test_heads_do_not_mix(run):
    inputs = make(9, 290, seed=7, device=DEVICE)
    together = right(run, inputs)
    alone = right(run, [x[4:5].clone() for x in inputs])
    assert error(together[4:5], alone.double()) < 1e-3


def test_same_answer_twice(run):
    inputs = make(8, 1500, seed=8, device=DEVICE)
    assert error(run(*inputs), run(*inputs).double()) < 1e-4
