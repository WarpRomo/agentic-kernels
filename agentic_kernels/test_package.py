"""What PyTorch users meet: refusals, torch.compile, layouts, threads. The answers themselves are
tested with the kernel's own tests: cd flash-attention && CHIP=cpu pytest tests --impl package"""

import threading

import pytest
import torch
import torch.nn.functional as F

import agentic_kernels
from agentic_kernels import flash_attention, flash_attention_fits


@pytest.fixture(params=["cpu"] + ["xpu"] * torch.xpu.is_available(), autouse=True)
def device(request):
    """Every test runs on the CPU, and on an Intel GPU if PyTorch has one."""
    make.device = request.param
    return request.param


def make(batch=2, heads=4, length=100, d=64, dtype=torch.float16):
    torch.manual_seed(0)
    return [torch.randn(batch, heads, length, d).to(dtype).to(make.device) for _ in range(3)]


def close(ours, q, k, v, causal=False):
    q, k, v = (x.cpu().float() for x in (q, k, v))
    theirs = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    return ours.dtype == torch.float16 and (ours.cpu().float() - theirs).abs().max() < 2e-3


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


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_other_types_are_refused(dtype):
    inputs = make(dtype=dtype)
    assert not flash_attention_fits(*inputs)
    with pytest.raises(ValueError, match="torch.float16"):
        flash_attention(*inputs)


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
    with torch.autocast(make.device, dtype=torch.bfloat16):
        assert torch.equal(flash_attention(q, k, v), flash_attention(q, k, v))
        assert flash_attention(q, k, v).dtype == torch.float16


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
