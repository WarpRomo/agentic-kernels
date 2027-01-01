"""Compare with 64-bit attention. The same tests run on every chip."""

import pytest
import torch

from attention.implementations import DEVICE, TYPES, YARDSTICK
from attention.reference import errors, reference

DEFAULT = next(iter(TYPES.values()))


def make(batch, heads, q_length, kv_length, d, dtype=DEFAULT, size=1.0):
    def random(length):
        return torch.randn(batch, heads, length, d, device=DEVICE, dtype=torch.float32)

    return (
        (random(q_length) * size).to(dtype),
        (random(kv_length) * size).to(dtype),
        random(kv_length).to(dtype),
    )


def check(run, q, k, v, causal=False):
    """No worse than 1.5x the error of a trusted 16-bit version on the same input.

    So the limit follows the type. bfloat16 keeps 7 binary digits after the leading one and float16
    keeps 10, so after rounding even a perfect answer is 8 times further off."""
    out = run(q, k, v, causal)
    assert out.shape == q.shape and out.dtype == q.dtype
    assert out.isfinite().all()
    exact = reference(q, k, v, causal)
    typical, worst = errors(out, exact)
    yardstick = YARDSTICK(q, k, v, causal)
    typical_limit, worst_limit = errors(yardstick, exact)
    assert typical <= 1.5 * typical_limit + 1e-6
    assert worst <= 2 * worst_limit + 1e-6


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("dtype", TYPES)
def test_settings(run, dtype, d, causal):
    check(run, *make(2, 3, 512, 512, d, TYPES[dtype]), causal)


@pytest.mark.parametrize("length", [1, 2, 15, 16, 17, 63, 65, 127, 129, 200, 1000, 2049])
@pytest.mark.parametrize("causal", [False, True])
def test_odd_lengths(run, length, causal):
    check(run, *make(1, 2, length, length, 64), causal)


@pytest.mark.parametrize("q_length, kv_length", [(1, 777), (777, 1), (130, 1500), (1500, 130)])
def test_different_lengths(run, q_length, kv_length):
    check(run, *make(2, 2, q_length, kv_length, 128))


@pytest.mark.parametrize("q_length, kv_length", [(130, 70), (300, 65), (70, 300)])
def test_causal_with_different_lengths(run, q_length, kv_length):
    q, k, v = make(1, 2, q_length, kv_length, 64)
    typical, _ = errors(run(q, k, v, True), reference(q, k, v, True))
    assert typical < 0.005


@pytest.mark.parametrize("dtype", TYPES)
@pytest.mark.parametrize("size", [0.01, 3.0, 8.0])
def test_flat_and_sharp_scores(run, size, dtype):
    check(run, *make(1, 2, 300, 900, 64, TYPES[dtype], size))


@pytest.mark.parametrize("dtype", TYPES)
@pytest.mark.parametrize("order", ["rising", "falling", "late spike", "early spike"])
@pytest.mark.parametrize("causal", [False, True])
def test_moving_maximum(run, order, dtype, causal):
    """The row maximum grows all the way, shrinks all the way, or jumps once."""
    q, k, v = make(1, 2, 1024, 1024, 64, TYPES[dtype])
    ramp = torch.linspace(-6, 6, 1024, device=DEVICE)
    if order == "falling":
        ramp = -ramp
    if "spike" in order:
        ramp = torch.zeros(1024, device=DEVICE)
        ramp[1000 if order == "late spike" else 3] = 12
    q = q * 0.1 + 1
    k = (k * 0.1 + ramp[:, None]).to(q.dtype)
    check(run, q, k, v, causal)


def test_same_scores_give_the_average(run):
    q, k, v = make(1, 1, 64, 640, 64)
    out = run(torch.zeros_like(q), k, v, False).double()
    assert (out - v.double().mean(2, keepdim=True)).abs().max() < 2e-3


@pytest.mark.parametrize("causal", [False, True])
def test_padding_is_never_read(run, causal):
    """Values just past the end of each head are NaN and must not leak in."""
    q, k, v = make(1, 1, 70, 70, 64)
    big = [torch.full((1, 1, 256, 64), float("nan"), dtype=q.dtype, device=DEVICE) for _ in "qkv"]
    for full, part in zip(big, (q, k, v)):
        full[:, :, :70] = part
    out = run(*(full[:, :, :70] for full in big), causal)
    assert torch.equal(out, run(q, k, v, causal))


@pytest.mark.parametrize("which", [0, 1, 2])
def test_nan_is_not_hidden(run, which):
    inputs = make(1, 1, 128, 128, 64)
    inputs[which][0, 0, 5, 7] = float("nan")
    out = run(*inputs, False)
    rows = out[0, 0, 5] if which == 0 else out[0, 0, :, 7]
    assert rows.isnan().all()


@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("length", [100, 128])
def test_infinity_in_the_last_row(run, length, d):
    """Blocks are filled up at the end. That mustn't turn an infinity into NaN."""
    q, k, v = make(1, 1, length, length, d)
    v[0, 0, -1, 7] = float("inf")
    for causal in (False, True):
        out = run(q, k, v, causal)
        assert out[0, 0, -1 if causal else slice(None), 7].eq(float("inf")).all()
        out[..., 7] = 0
        assert out.isfinite().all()


def test_same_answer_twice(run):
    q, k, v = make(2, 4, 700, 700, 128)
    assert torch.equal(run(q, k, v, True), run(q, k, v, True))


def test_big_output(run):
    """32 MB out. On an Intel GPU under WSL2, copying that in one go crashes the driver."""
    q, k, v = make(1, 64, 4096, 64, 64)
    out = run(q, k, v, False)
    typical, _ = errors(out[:, -1:], reference(q[:, -1:], k[:, -1:], v[:, -1:]))
    assert typical < 0.005


@pytest.mark.parametrize("change", [{"batch": 1}, {"heads": 1}, {"d": 128}, {"length": 0}])
def test_shapes_that_do_not_fit_are_refused(run, change):
    """Otherwise a kernel would read past the end of K and V."""
    size = {"batch": 2, "heads": 3, "length": 40, "d": 64}
    make = lambda x: torch.zeros(*x.values(), dtype=DEFAULT, device=DEVICE)  # noqa: E731
    small = make(size | change)
    with pytest.raises((AssertionError, ValueError)):
        run(make(size), small, small)
