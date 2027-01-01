"""What PyTorch users meet: refusals, torch.compile, layouts, threads. The answers themselves are
tested with the kernel's own tests: cd flash-attention && CHIP=cpu pytest tests --impl package"""

import threading

import pytest
import torch
import torch.nn.functional as F

import agentic_kernels
from agentic_kernels import flash_attention, flash_attention_fits


@pytest.fixture(params=["cpu", "cpu-bf16"] + ["xpu"] * torch.xpu.is_available(), autouse=True)
def device(request):
    """Every test runs on the CPU in both types, and on an Intel GPU if PyTorch has one."""
    make.device, _, bf16 = request.param.partition("-")
    make.dtype = torch.bfloat16 if bf16 else torch.float16
    return make.device


def make(batch=2, heads=4, length=100, d=64, dtype=None):
    torch.manual_seed(0)
    dtype = dtype or make.dtype
    return [torch.randn(batch, heads, length, d).to(dtype).to(make.device) for _ in range(3)]


def close(ours, q, k, v, causal=False):
    q, k, v = (x.cpu().float() for x in (q, k, v))
    theirs = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    # Rounding alone moves a value between 2 and 4 by up to 0.001 in float16 and 0.008 in bfloat16
    limit = 2e-3 if make.dtype == torch.float16 else 1e-2
    return ours.dtype == make.dtype and (ours.cpu().float() - theirs).abs().max() < limit


@pytest.mark.parametrize("causal", [False, True])
def test_same_arguments_as_pytorch(causal):
    q, k, v = make()
    assert close(flash_attention(q, k, v, is_causal=causal), q, k, v, causal)
    assert close(flash_attention(query=q, key=k, value=v, scale=64**-0.5), q, k, v)


def test_inputs_the_way_a_model_has_them():
    q, k, v = (x.transpose(1, 2).contiguous().transpose(1, 2) for x in make())
    assert not q.is_contiguous() and close(flash_attention(q, k, v), q, k, v)
    q, k, v = (x[0] for x in (q, k, v))  # no batch
    assert close(flash_attention(q, k, v), q, k, v)


def test_answers_do_not_mix():
    """On a CPU the memory for copies is used again: after a larger call, a smaller one, in and out of
    inference mode, with only some inputs to copy, and for inputs too large to keep."""
    flash_attention(*make())
    for length, which in [(200, "qkv"), (50, "k"), (300, "qv"), (20, "qkv"), (11000, "qkv")]:
        for mode in (torch.inference_mode, torch.no_grad):
            inputs = make(batch=1, heads=17, length=length)
            turned = [
                x.transpose(1, 2).contiguous().transpose(1, 2) if name in which else x
                for name, x in zip("qkv", inputs)
            ]
            with mode():
                out = flash_attention(*turned, is_causal=True)
                before = out.clone()
                flash_attention(*(x + 1 for x in turned))
            assert torch.equal(before, flash_attention(*inputs, is_causal=True))
            assert torch.equal(out, before)


def test_other_types_are_refused(device):
    (q, k, v), (q16, k16, _) = make(dtype=torch.float32), make(dtype=torch.bfloat16)
    half = q.half(), k.half(), v.half()
    wrong = [(q, k, v), (q16, *half[1:]), (half[0], k16, half[2]), (*half[:2], v)]
    if device == "xpu":
        wrong.append(make(dtype=torch.bfloat16))
    for inputs in wrong:
        assert not flash_attention_fits(*inputs)
        with pytest.raises(ValueError, match="torch.float16"):
            flash_attention(*inputs)


def test_rounding_to_bfloat16():
    """One key gives V itself, and two equal keys the average. PyTorch has to round that the same way,
    also when it lies right between two numbers."""
    if make.dtype != torch.bfloat16:
        pytest.skip("only for bfloat16")
    every = torch.arange(1 << 16, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    v = every.view(1, -1, 1, 64)
    zeros = torch.zeros_like(v)
    assert torch.equal(flash_attention(zeros, zeros, v).nan_to_num(7), v.nan_to_num(7))
    a = every[every.abs().float().sub(1).abs() < 0.9][:192].float()  # close enough to add exactly
    a = a.view(1, 3, 1, 64)
    b = a + a.abs() * 2**-7
    pair = torch.cat([a, b], 2).bfloat16()
    exact = pair.float().mean(2, keepdim=True).bfloat16()
    zeros = torch.zeros_like(pair)
    assert torch.equal(flash_attention(zeros[:, :, :1], zeros, pair), exact)


@pytest.mark.parametrize("size", [1e-30, 1e10, 1e17])
def test_numbers_that_float16_cannot_hold(size):
    if make.dtype != torch.bfloat16:
        pytest.skip("only for bfloat16")
    q, k, v = make()
    small = flash_attention(q, k, v * size) / size
    assert close(small, q, k, v)
    q, k = -(q.abs() + 1) * size, (k.abs() + 1) * min(size, 1e15)  # scores down to about -1e34
    theirs = F.scaled_dot_product_attention(q.float(), k.float(), v.float())
    assert (
        theirs.isfinite().all() and (flash_attention(q, k, v).float() - theirs).abs().max() < 0.02
    )


def test_what_it_cannot_do_is_refused():
    q, k, v = make()
    for more, why in [
        ({"attn_mask": torch.ones(100, 100).bool()}, "mask"),
        ({"dropout_p": 0.1}, "dropout"),
        ({"scale": 1.0}, "scale"),
    ]:
        with pytest.raises(ValueError, match=why):
            flash_attention(q, k, v, **more)
    for shapes, why in [
        ((q, k[:1], v[:1]), "fit together"),  # PyTorch would repeat these
        ((q, k, v[:, :, :50]), "fit together"),
        ((q[..., :32], k[..., :32], v[..., :32]), "64 or 128"),
        ((q, k[:, :, :0], v[:, :, :0]), "at least one key"),
        ((q.to("meta"), k, v), "same Intel GPU"),
    ]:
        assert not flash_attention_fits(*shapes)
        with pytest.raises(ValueError, match=why):
            flash_attention(*shapes)
        if shapes[0].device == k.device:  # the operator itself as well
            with pytest.raises(ValueError, match=why):
                torch.ops.agentic_kernels.flash_attention(*shapes, False)
        on_meta = [x.to("meta") for x in shapes]  # and while compiling
        if why != "same Intel GPU":
            with pytest.raises(ValueError, match=why):
                torch.ops.agentic_kernels.flash_attention(*on_meta, False)


def test_gradients_are_refused():
    q, k, v = make()
    q.requires_grad_()
    with pytest.raises(ValueError, match="no gradients"):
        flash_attention(q, k, v)
    with torch.no_grad():
        assert close(flash_attention(q, k, v), q.detach(), k, v)
    with torch.inference_mode():
        flash_attention(q, k, v)


def test_in_a_compiled_model(device):
    def model(q, k, v):
        return flash_attention(q * 1, k, v, is_causal=True) + 1

    q, k, v = make()
    # Writing code for an Intel GPU needs Intel's ocloc program, so only PyTorch's tracing is tested
    fast = torch.compile(
        model, fullgraph=True, backend="aot_eager" if device == "xpu" else "inductor"
    )
    assert torch.equal(fast(q, k, v), model(q, k, v))
    for length in (77, 130):  # other sizes, laid out the way a model has them
        q, k, v = (x.transpose(1, 2).contiguous().transpose(1, 2) for x in make(length=length))
        out = fast(q, k, v)
        assert torch.equal(out, model(q, k, v)) and out.is_contiguous()


def test_first_call_from_many_threads():
    agentic_kernels.library._load.cache_clear()
    agentic_kernels.intel.program.cache_clear()
    (q, k, v), answers = make(), []
    threads = [
        threading.Thread(target=lambda: answers.append(flash_attention(q, k, v))) for _ in range(6)
    ]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(answers) == 6 and all(torch.equal(x, answers[0]) for x in answers)


@pytest.mark.parametrize("at", [25, 30, 31, 32, 39])
@pytest.mark.parametrize("d", [64, 128])
def test_nan_in_a_hidden_token(device, d, at):
    """A token that is_causal hides leaves no trace on a CPU, also if it is NaN. PyTorch's own
    kernel there (2.16) turns earlier rows into NaN when the hidden NaN is in V. The Intel GPU's
    kernel handles 16 keys and up to 10 rows at a time, and in there a weight of 0 times NaN is NaN.
    So up to 24 rows before it can change."""
    q, k, v = make(length=40, d=d)
    clean = flash_attention(q, k, v, is_causal=True)
    k[:, :, at], v[:, :, at] = float("nan"), float("nan")
    out = flash_attention(q, k, v, is_causal=True)
    safe = at if device == "cpu" else at - 24
    same = torch.equal(out[:, :, :safe], clean[:, :, :safe])
    assert same and bool(out[:, :, at:].isnan().all())


def test_autocast_changes_nothing():
    q, k, v = make()
    other = torch.float16 if make.dtype == torch.bfloat16 else torch.bfloat16
    with torch.autocast(make.device, dtype=other):
        assert torch.equal(flash_attention(q, k, v), flash_attention(q, k, v))
        assert flash_attention(q, k, v).dtype == make.dtype


def test_in_line_with_other_work():
    """A GPU works later than Python. What PyTorch does before and after has to wait for it."""
    q, k, v = make(heads=8, length=1000)
    expected = flash_attention(q + 1, k, v) * 2
    for _ in range(20):
        x = q.clone()
        x += 1
        out = flash_attention(x, k, v)
        x.zero_()  # changed right after the call
        assert torch.equal(out * 2, expected)
