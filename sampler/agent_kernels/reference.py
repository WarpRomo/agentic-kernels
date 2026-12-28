"""What the right answer is, in plain PyTorch with 64-bit floats, and a checker for it.

Order each row by logit, highest first, with ties going to the lowest token id. Top-k keeps
the first k. Top-p then keeps the shortest prefix whose share of the remaining probability
reaches p. Everything else becomes -inf.
"""

import torch

NEG_INF = float("-inf")
# How far, in probability, a top-p cut may sit from the exact one. The kernels compute
# exp() in 32 bits, so a cut that lands almost exactly on p can go either way.
MASS_TOLERANCE = 1e-7


def reference(logits, k=None, p=None):
    """Slow and exact. Returns a new tensor."""
    order, budget, mass = _sorted(logits, k)
    ranks = torch.arange(logits.shape[1], device=logits.device)
    keep = ranks < budget[:, None]
    if p is not None:
        before = torch.cat([torch.zeros_like(mass[:, :1]), mass[:, :-1]], dim=1)
        target = p.double()[:, None]
        keep &= (target >= 1) | (before < target) | (ranks == 0)
    keep = torch.zeros_like(keep).scatter_(1, order, keep)
    return logits.masked_fill(~keep, NEG_INF)


def check(source, actual, k=None, p=None) -> None:
    """Raise AssertionError unless actual is a correct masking of source."""
    order, budget, mass = _sorted(source, k)
    kept = (actual > NEG_INF).gather(1, order)
    count = kept.sum(1)
    ranks = torch.arange(source.shape[1], device=source.device)
    assert torch.equal(kept, ranks < count[:, None]), (
        "the kept tokens are not the best ones in order"
    )
    is_kept = actual > NEG_INF
    assert torch.equal(actual[is_kept], source[is_kept]), "a kept logit changed value"
    dropped = actual[~is_kept]
    assert (dropped.isneginf() | dropped.isnan()).all()
    if p is None:
        assert torch.equal(count, budget), "top-k kept the wrong number of tokens"
        return
    assert ((count >= 1) | (budget == 0)).all(), "a row lost all its tokens"
    at = mass.gather(1, (count - 1).clamp_min(0)[:, None])[:, 0]
    before = mass.gather(1, (count - 2).clamp_min(0)[:, None])[:, 0]
    before = torch.where(count <= 1, 0.0, before)
    target = p.double()
    enough = at >= target - MASS_TOLERANCE
    minimal = before <= target + MASS_TOLERANCE
    good = torch.where(p >= 1, count == budget, (count <= budget) & enough & minimal)
    assert (good | (budget == 0)).all(), "the top-p cut is in the wrong place"


def _sorted(logits, k):
    """Token order, how many tokens top-k allows, and the running probability."""
    clean = logits.masked_fill(logits.isnan(), NEG_INF)
    order = clean.argsort(dim=1, descending=True, stable=True)
    budget = (clean > NEG_INF).sum(1)
    if k is not None:
        budget = torch.minimum(k.long().clamp_min(1), budget)
    ranks = torch.arange(logits.shape[1], device=logits.device)
    values = clean.gather(1, order).double()
    values = values.masked_fill(ranks >= budget[:, None], NEG_INF)
    return order, budget, values.softmax(1).cumsum(1)
