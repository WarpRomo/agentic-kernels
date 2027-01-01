"""Checks that agents never hear about, run by the loop on every new best kernel. They mix what
the visible tests try one at a time, with other seeds and sizes. Above all, they look for numbers
that don't fit 16 bits.

The limits come from 200 random mixtures, measured before an agent worked against them. Ours (v5),
FlashQLA and flash-linear-attention were off by at most 0.0045, 0.0058 and 0.0058 over a whole
answer, and by 0.0064, 0.0064 and 0.0081 in the worst single head of a text of 8 tokens or more. BF16
itself rounds by up to 0.0039. In shorter texts a single head's exact answer can be almost zero by
chance, and then the public kernels were up to 0.25 off. So single heads only count from 8 tokens.

In one test here, test_random_mixtures_in_a_model[6], the two public kernels are just over the limit
(0.0061). They round the scaled keys to BF16. FlashQLA is up to 0.015 off in test_slow_learning, and
flash-linear-attention 0.0066 in test_sums_as_large_as_they_can_get with keys longer than 1, which it isn't
made for. FlashQLA can't run some numbers of heads, such as 5 and 26."""

import os
import random

import pytest
import torch

from gdn.inputs import DEVICE, make
from gdn.reference import as_used, error, reference
from tests.test_gated_deltanet import LIMIT, random_state

pytestmark = pytest.mark.skipif(os.environ.get("CHIP", "nvidia") != "nvidia", reason="for NVIDIA")

LIMIT_OF_A_HEAD = 0.01


def errors(run, inputs, state=None, model=False):
    """(error of the whole answer, error of the worst single head). One bad head disappears in the
    sum over many. The larger of output and final state counts."""
    q, k, v, gate, beta = inputs
    more = dict(use_qk_l2norm_in_kernel=True) if model else {}
    results = run(*inputs, state, **more)
    if model:
        q, k = as_used(q, k, v.shape[2])
    whole, single = [], []
    for result, exact, heads in zip(results, reference(q, k, v, gate, beta, state), (2, 1)):
        assert result.isfinite().all()
        exact = exact.float().double()  # what 32 bits can't hold is zero
        whole.append(off(result, exact))
        single += [off(a, b) for a, b in zip(result.unbind(heads), exact.unbind(heads))]
    return max(whole), max(single)


def check(run, inputs, state=None, model=False):
    whole, single = errors(run, inputs, state, model)
    assert whole < LIMIT
    assert single < LIMIT_OF_A_HEAD or inputs[2].shape[1] < 8


def off(result, exact):
    if not exact.any():  # then there is nothing to be relative to
        return float(result.any())
    return error(result, exact)


def mixture(number):
    r = random.Random(3000 + number)
    batch, heads = r.choice([1, 2, 5]), r.choice([1, 3, 8, 26, 40])
    tokens = round(2 ** r.uniform(0, 9.5))
    inputs = make(batch, tokens, heads, keep=r.choice([0.5, 4, 8, 16]), seed=3000 + number)
    q, k, v, gate, beta = inputs
    state = random_state(batch, heads) if r.random() < 0.6 else None
    if r.random() < 0.3:  # each head has values of another size, from tiny to huge
        v *= 10 ** (torch.rand(heads, 1, device=DEVICE) * 12 - 6)
        state = None
    if r.random() < 0.3:  # a few channels are far larger than the rest
        v[..., r.randrange(128)] *= 1000
    if r.random() < 0.3:
        v[..., r.randrange(128)] = 0
    if r.random() < 0.3:
        beta[:] = r.choice([0.0, 1.0])
    if r.random() < 0.3:
        gate[:, r.randrange(tokens)] = -200
    if r.random() < 0.3:  # only some channels of the keys are used
        k[..., 8:] = 0
        k[:] = torch.nn.functional.normalize(k.float(), dim=-1)
    return inputs, state


@pytest.mark.parametrize("number", range(40))
def test_random_mixtures(run, number):
    check(run, *mixture(number))


@pytest.mark.parametrize("number", range(12))
def test_random_mixtures_in_a_model(run, number):
    (q, k, *rest), state = mixture(100 + number)
    powers = torch.rand(2, *q.shape[:3], 1, device=DEVICE) * 20 - 10
    q, k = ((x.float() * 10**p).bfloat16() for x, p in zip((q, k), powers))
    check(run, (q, k, *rest), state, model=True)


@pytest.mark.parametrize("size", [1e-30, 1e-12, 1e-4, 1e4, 1e12, 1e30])
def test_sizes(run, size):
    """The whole problem scales with v and the state, far outside what 16-bit floats can hold."""
    q, k, v, gate, beta = make(1, 200, 3, seed=7)
    inputs = (q, k, (v.float() * size).bfloat16(), gate, beta)
    check(run, inputs, random_state(1, 3) * size)


@pytest.mark.parametrize("ratio", [1e-8, 1e-4, 1e4, 1e8])
def test_state_and_values_of_different_sizes(run, ratio):
    q, k, v, gate, beta = make(1, 200, 3, seed=8)
    check(run, (q, k, v, gate, beta), random_state(1, 3) * ratio)


@pytest.mark.parametrize("token", [0, 31, 32, 77, 199])
def test_one_huge_value(run, token):
    q, k, v, gate, beta = make(1, 200, 3, seed=9)
    v[:, token] *= 3e4
    check(run, (q, k, v, gate, beta), random_state(1, 3))


def test_many_tokens_without_forgetting(run):
    """Rounding could add up over thousands of tokens."""
    q, k, v, gate, beta = make(1, 6000, 2, seed=10)
    check(run, (q, k, v, gate * 0, beta), random_state(1, 2))


@pytest.mark.parametrize("beta", [1e-2, 1e-3, 1e-4])
def test_slow_learning(run, beta):
    """Thousands of tiny steps to the same place. If the state is rounded to 16 bits on the way, each
    step is rounded away and the memory gets stuck."""
    q, k, v, gate, b = make(1, 6000, 2, seed=12)
    k[:] = k[:, :1]
    v[:] = v[:, :1]
    q[:] = k
    check(run, (q, k, v, gate * 0, torch.full_like(b, beta)), random_state(1, 2) * 0.1)


@pytest.mark.parametrize("length", [1, 1.9])
@pytest.mark.parametrize("sign", [1, -1])
def test_sums_as_large_as_they_can_get(run, length, sign):
    """All numbers of a key, of a query and of a column of the state point the same way, so nothing
    cancels. Random inputs stay more than ten times below this."""
    q, k, v, gate, b = make(1, 130, 2, seed=13)
    q[:] = k[:] = length / 128**0.5
    v[:] = 1.99 * sign
    k[:, 1::2] *= -1
    v[:, 1::2] *= -1
    state = torch.full((1, 2, 128, 128), 1.99 * sign, device=DEVICE)
    check(run, (q, k, v, gate * 0.01, b * 0.1), state)


def test_heads_and_texts_do_not_mix(run):
    inputs = make(3, 90, 5, seed=11)
    together, _ = run(*inputs, None)
    for b in range(3):
        for h in range(5):
            alone, _ = run(*(x[b : b + 1, :, h : h + 1].clone() for x in inputs), None)
            assert torch.equal(alone[0, :, 0], together[b, :, h])
