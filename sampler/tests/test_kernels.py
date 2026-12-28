"""Every kernel against the exact 64-bit answer."""

import pytest
import torch

from agent_kernels.inputs import make_logits, make_param
from agent_kernels.reference import check

GLM, QWEN = 154880, 248320  # vocab sizes of GLM-5.3 and Qwen3.8

CASES = [
    # kind, rows, vocab, k, p
    ("peaked", 8, GLM, None, 0.95),
    ("peaked", 64, QWEN, 20, 0.95),
    ("peaked", 3, GLM, None, 0.9999),
    ("zipf", 8, GLM, None, 0.9),
    ("zipf", 4, QWEN, None, 0.95),
    ("zipf", 8, GLM, 100, 0.9),
    ("zipf", 8, GLM, 50, None),
    ("normal", 8, GLM, 1000, None),
    ("normal", 8, GLM, 5000, 0.9),
    ("normal", 8, GLM, None, 0.99),
    ("normal", 1, GLM, 1, None),
    ("normal", 8, GLM, GLM - 1, None),
    ("normal", 5, 1000, 50, 0.9),
    ("normal", 5, 65537, 200, 0.5),
    ("normal", 5, 17, 3, 0.5),
    ("bf16", 8, GLM, 300, None),
    ("bf16", 8, GLM, None, 0.95),
    ("bf16", 8, GLM, 300, 0.95),
    ("zeros", 4, 65536, 20, 0.5),
    ("zeros", 4, 65536, None, 0.5),
    ("huge", 4, GLM, 1000, None),
    ("huge", 4, GLM, None, 0.5),
    ("huge", 4, GLM, 1000, 0.95),
    ("grammar", 8, GLM, 300, None),
    ("grammar", 8, GLM, 50, 0.95),
    ("grammar", 8, GLM, None, 0.95),
    ("negative", 8, GLM, 20, 0.95),
    # Different settings on neighbouring rows, some of them switched off.
    ("normal", 31, GLM, [20, GLM, 7, 400, GLM], [0.9, 0.5, 1.0, 0.99]),
    ("zipf", 31, GLM, [20, GLM, 7, 400, GLM], [0.9, 0.5, 1.0, 0.99]),
]


@pytest.mark.parametrize("kind,rows,vocab,k,p", CASES)
def test_exact(impl, kind, rows, vocab, k, p):
    source = make_logits(kind, rows, vocab, seed=1)
    k = make_param(k, rows, torch.int32)
    p = make_param(p, rows, torch.float32)
    check(source, impl(source.clone(), k, p), k, p)


def test_odd_values(impl):
    """-inf, NaN, signed zeros and a fully masked row. NaN is tried only with top-k:
    vLLM's kernel promises nothing for NaN with top-p alone."""
    source = make_logits("normal", 5, GLM, seed=2)
    source[0] = float("-inf")
    source[1, ::3] = float("nan")
    source[2] = -30.0
    source[2, 0:200:5] = torch.tensor([0.0, -0.0] * 20, device="cuda")
    source[3] = float("-inf")
    source[3, [5, 90, 4000]] = torch.tensor([1.0, 3.0, 2.0], device="cuda")
    k = make_param(20, 5, torch.int32)
    p = make_param(0.9, 5, torch.float32)
    for ks, ps in ((k, None), (k, p)):
        check(source, impl(source.clone(), ks, ps), ks, ps)
    source = source.nan_to_num(nan=0.0, neginf=float("-inf"))
    check(source, impl(source.clone(), None, p), None, p)


def test_padded_rows_leave_the_padding_alone(impl):
    vocab, stride = 50000, 50016
    table = make_logits("normal", 6, stride, seed=3)
    source = table.clone()
    k = make_param(40, 6, torch.int32)
    impl(table[:, :vocab], k, None)
    check(source[:, :vocab], table[:, :vocab], k, None)
    assert torch.equal(table[:, vocab:], source[:, vocab:])


def test_same_answer_every_time(impl):
    source = make_logits("zipf", 16, GLM, seed=4)
    p = make_param(0.9, 16, torch.float32)
    first = impl(source.clone(), None, p)
    for _ in range(5):
        assert torch.equal(first, impl(source.clone(), None, p))


def test_top_p_never_undoes_top_k(impl):
    """A p so close to 1 that the top-p cut lands on the last token top-k kept."""
    source = make_logits("normal", 256, GLM, seed=7)
    k = make_param([20, 21, 22, 23], 256, torch.int32)
    p = make_param(0.99, 256, torch.float32)
    check(source, impl(source.clone(), k, p), k, p)


def test_random(impl):
    """Many small random problems, where odd shapes and cuts are likely."""
    gen = torch.Generator().manual_seed(5)

    def draw(low, high):
        return int(torch.randint(low, high, (1,), generator=gen))

    kinds = ["normal", "bf16", "zipf", "peaked"]
    for seed in range(60):
        rows, vocab = draw(1, 40), draw(300, 9000)
        source = make_logits(kinds[seed % 4], rows, vocab, seed)
        k = torch.randint(1, vocab + 50, (rows,), generator=gen).int().cuda()
        p = (torch.rand(rows, generator=gen) * 1.05).cuda()
        check(source, impl(source.clone(), k, p), k, p)
