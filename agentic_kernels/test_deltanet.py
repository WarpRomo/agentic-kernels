"""What PyTorch users meet with Gated DeltaNet. The answers themselves are tested with the kernel's
own tests: cd gated-deltanet && python -m pytest --impl package"""

import threading

import pytest
import torch
import torch.nn.functional as F

import agentic_kernels
from agentic_kernels import gated_deltanet, gated_deltanet_fits

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or bool(torch.version.hip), reason="needs an NVIDIA GPU"
)


def make(batch=2, tokens=100, heads=4, key_heads=None, long=1):
    """The way a model calls it: q and k of any length. long=0 makes their length 1."""
    torch.manual_seed(0)
    q, k = (torch.randn(batch, tokens, key_heads or heads, 128) for _ in range(2))
    lengths = torch.rand(batch, tokens, key_heads or heads, 1) * 6 - 3
    q, k = (F.normalize(x, dim=-1) * 10 ** (lengths * long) for x in (q, k))
    v, g = (
        torch.randn(batch, tokens, heads, 128),
        F.logsigmoid(torch.rand(batch, tokens, heads) * 8),
    )
    beta = torch.randn(batch, tokens, heads).sigmoid()
    q, k, v, beta = (x.bfloat16().cuda() for x in (q, k, v, beta))
    return q, k, v, g.cuda(), beta


def exact(q, k, v, g, beta, state=None, scale=128**-0.5):
    """One token at a time, in 64 bits. Lengths as flash-linear-attention works them out."""
    q, k = (x.double() / (x.double().square().sum(-1, True) + 1e-6).sqrt() for x in (q, k))
    q, k = (x.repeat_interleave(v.shape[2] // x.shape[2], dim=2) for x in (q, k))
    v, g, beta, out = v.double(), g.double(), beta.double(), []
    batch, tokens, heads, d = v.shape
    state = torch.zeros(batch, heads, d, d).to(v) if state is None else state.double()
    for t in range(tokens):
        state = state * g[:, t, :, None, None].exp()
        wrong_by = v[:, t] - torch.einsum("bhk,bhkv->bhv", k[:, t], state)
        state = state + torch.einsum("bhk,bhv->bhkv", k[:, t], beta[:, t, :, None] * wrong_by)
        out.append(scale * torch.einsum("bhk,bhkv->bhv", q[:, t], state))
    return torch.stack(out, 1), state


def close(a, b):
    return ((a.double() - b).norm() / b.norm()).item() < 0.006


@pytest.mark.parametrize("batch, heads", [(2, 4), (2, 32)])  # the kernel has two ways to add up
@pytest.mark.parametrize("share", [1, 2, 4])
def test_the_way_a_model_calls_it(batch, heads, share):
    """Lengths of q and k from 0.001 to 1000, and `share` heads of v for each of theirs."""
    inputs = make(batch=batch, heads=heads, key_heads=heads // share)
    start = torch.randn(batch, heads, 128, 128).cuda()
    for state in (None, start, start.bfloat16()):
        out, final = gated_deltanet(
            *inputs, initial_state=state, output_final_state=True, use_qk_l2norm_in_kernel=True
        )
        right, last = exact(*inputs, state)
        assert out.dtype == torch.bfloat16 and final.dtype == torch.float32
        assert close(out, right) and close(final, last)
    out, final = gated_deltanet(*inputs, scale=0.5, use_qk_l2norm_in_kernel=True, chunk_size=64)
    assert final is None and close(out, exact(*inputs, scale=0.5)[0])


@pytest.mark.parametrize("batch, heads", [(1, 48), (1, 49), (4, 12), (7, 7)])
def test_both_sides_of_the_switch_between_two_kernels(batch, heads):
    inputs = make(batch=batch, heads=heads)
    out = gated_deltanet(*inputs, output_final_state=True, use_qk_l2norm_in_kernel=True)
    assert all(close(a, b) for a, b in zip(out, exact(*inputs)))


@pytest.mark.parametrize("heads", [4, 64])
def test_shared_heads_are_the_same_as_copies(heads):
    q, k, *rest = make(heads=heads, key_heads=heads // 2, long=0)
    copies = [x.repeat_interleave(2, dim=2) for x in (q, k)]
    for norm in (False, True):
        more = {"use_qk_l2norm_in_kernel": norm, "output_final_state": True}
        ours, same = gated_deltanet(q, k, *rest, **more), gated_deltanet(*copies, *rest, **more)
        assert torch.equal(ours[0], same[0]) and torch.equal(ours[1], same[1])


def test_a_key_of_zeros_writes_nothing():
    q, k, v, g, beta = make(long=0)
    k[:, 50], q[:, 60] = 0, 0
    call = lambda v: gated_deltanet(q, k, v, g, beta, use_qk_l2norm_in_kernel=True)[0]  # noqa: E731
    out = call(v)
    assert out.isfinite().all() and not out[:, 60].any()
    v[:, 50] = 100
    assert close(call(v), out.double())
    out = gated_deltanet(q, k, v, g, beta, use_qk_l2norm_in_kernel=True, output_final_state=True)
    assert all(close(a, b) for a, b in zip(out, exact(q, k, v, g, beta)))


@pytest.mark.parametrize("heads", [4, 64])
def test_a_gate_that_forgets_everything(heads):
    """exp(-infinity) is 0. From there on, the answer only depends on later tokens."""
    q, k, v, g, beta = make(heads=heads)
    g[:, 40], g[:, 70, 1] = -float("inf"), -1e7
    more = dict(output_final_state=True, use_qk_l2norm_in_kernel=True)
    out, final = gated_deltanet(q, k, v, g, beta, **more)
    right, last = exact(q, k, v, g, beta)
    assert close(out, right) and close(final, last)


def test_inputs_that_start_anywhere_in_memory():
    def moved(x):
        larger = torch.empty(x.numel() + 1, dtype=x.dtype, device=x.device)
        larger[1:] = x.flatten()
        return larger[1:].view(x.shape)

    inputs, start = make(), torch.randn(2, 4, 128, 128).cuda()
    more = dict(output_final_state=True, use_qk_l2norm_in_kernel=True)
    first = gated_deltanet(*inputs, initial_state=start, **more)
    second = gated_deltanet(*map(moved, inputs), initial_state=moved(start), **more)
    assert all(torch.equal(a, b) for a, b in zip(first, second))


def test_options_for_other_parts_of_a_model_are_ignored():
    inputs = make(long=0)
    more = {"use_cache": True, "chunk_size": 64, "cu_seqlens": None, "state_v_first": False}
    assert torch.equal(gated_deltanet(*inputs, **more)[0], gated_deltanet(*inputs)[0])


def test_turned_inputs():
    """Not in the kernel's order in memory."""
    inputs = make(long=0)
    right = gated_deltanet(*inputs)[0]
    turned = [x.transpose(1, 2).contiguous().transpose(1, 2) for x in inputs]
    assert not turned[0].is_contiguous() and torch.equal(gated_deltanet(*turned)[0], right)


def test_no_tokens():
    inputs, state = make(tokens=0), torch.randn(2, 4, 128, 128).cuda()
    out, final = gated_deltanet(*inputs, initial_state=state, output_final_state=True)
    assert out.shape == (2, 0, 4, 128) and torch.equal(final, state)
    assert not gated_deltanet(*inputs, output_final_state=True)[1].any()


def test_what_it_cannot_do_is_refused():
    q, k, v, g, beta = make()
    for more, why in [
        ({"cu_seqlens": torch.tensor([0, 100])}, "cu_seqlens"),
        ({"state_v_first": True}, "state_v_first"),
        ({"use_gate_in_kernel": True}, "use_gate_in_kernel"),
        ({"return_intermediate_states": True}, "return_intermediate_states"),
    ]:
        with pytest.raises(ValueError, match=why):
            gated_deltanet(q, k, v, g, beta, **more)
    for wrong, why in [
        ((q.float(), k, v, g, beta), "bfloat16"),
        ((q.half(), k.half(), v.half(), g, beta.half()), "bfloat16"),
        ((q, k, v, g.bfloat16(), beta), "float32"),
        ((q[..., :64], k[..., :64], v, g, beta), "128"),
        ((q[:1], k[:1], v, g, beta), "fit together"),  # broadcasting would repeat these
        ((q, k[:, :50], v, g, beta), "fit together"),
        ((q, k, v, g[:, :, :1], beta), "fit together"),
        ((q[:, :, :3], k[:, :, :3], v, g, beta), "multiple"),
        ((q, k, v, g, beta, torch.zeros(2, 4, 128, 64).cuda()), "initial_state"),
        ((q.cpu(), k, v, g, beta), "same NVIDIA GPU"),
    ]:
        assert not gated_deltanet_fits(*wrong)
        with pytest.raises(ValueError, match=why):
            gated_deltanet(*wrong[:5], initial_state=(*wrong, None)[5])
        rest = (0.1, False, *wrong[5:])
        with pytest.raises(ValueError, match=why):  # the operator itself as well
            torch.ops.agentic_kernels.gated_deltanet(*wrong[:5], *rest)
        if why != "same NVIDIA GPU":  # and while compiling
            on_meta = [x.to("meta") if isinstance(x, torch.Tensor) else x for x in rest]
            with pytest.raises(ValueError, match=why):
                torch.ops.agentic_kernels.gated_deltanet(
                    *(x.to("meta") for x in wrong[:5]), *on_meta
                )


@pytest.mark.parametrize("which", range(6))
def test_gradients_are_refused(which):
    inputs = [*make(), torch.zeros(2, 4, 128, 128).cuda()]
    inputs[which].requires_grad_()
    call = lambda: gated_deltanet(*inputs[:5], initial_state=inputs[5])  # noqa: E731
    with pytest.raises(ValueError, match="no gradients"):
        call()
    with torch.no_grad():
        call()
    with torch.inference_mode():
        call()


def test_in_a_compiled_model():
    def model(q, k, v, g, beta):
        out, final = gated_deltanet(
            q * 1, k, v, g, beta, output_final_state=True, use_qk_l2norm_in_kernel=True
        )
        return out + 1, final * 2

    fast = torch.compile(model, fullgraph=True)
    for tokens in (100, 77, 130):
        inputs = make(tokens=tokens, key_heads=2)
        for a, b in zip(fast(*inputs), model(*inputs)):
            assert torch.equal(a, b)


def test_first_call_from_many_threads():
    agentic_kernels.library._load.cache_clear()
    inputs, answers = make(long=0), []
    threads = [
        threading.Thread(target=lambda: answers.append(gated_deltanet(*inputs)[0]))
        for _ in range(6)
    ]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(answers) == 6 and all(torch.equal(x, answers[0]) for x in answers)


def test_in_line_with_other_work():
    """A GPU works later than Python. What PyTorch does before and after has to wait for it."""
    q, k, v, g, beta = make(batch=4, tokens=3000, heads=16, long=0)
    expected = gated_deltanet(q, k, v + 1, g, beta)[0] * 2
    busy = torch.randn(4096, 4096).cuda()
    for stream in [torch.cuda.current_stream(), torch.cuda.Stream()] * 5:
        torch.cuda.synchronize()
        with torch.cuda.stream(stream):
            busy @ busy
            x = v.clone()
            x += 1
            out = gated_deltanet(q, k, x, g, beta)[0]
            x.zero_()  # changed right after the call
            assert torch.equal(out * 2, expected)


def test_autocast_changes_nothing():
    inputs = make()
    expected = gated_deltanet(*inputs, use_qk_l2norm_in_kernel=True)[0]
    with torch.autocast("cuda", dtype=torch.float16):
        assert torch.equal(gated_deltanet(*inputs, use_qk_l2norm_in_kernel=True)[0], expected)
