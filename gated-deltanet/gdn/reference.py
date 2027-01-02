"""The exact answer: Gated DeltaNet one token at a time, in 64-bit floats."""

import torch


def reference(q, k, v, gate, beta, state=None):
    """q, k, v: [batch, tokens, heads, D]. gate (log of the decay), beta: [batch, tokens, heads].
    Returns the output, shaped like v, and the final state [batch, heads, D, D]."""
    q, k, v, gate, beta = (x.double() for x in (q, k, v, gate, beta))
    batch, tokens, heads, d = v.shape
    if state is None:
        state = torch.zeros(batch, heads, d, d, device=v.device)
    state, out = state.double(), torch.empty_like(v)
    for t in range(tokens):
        state = state * gate[:, t, :, None, None].exp()  # forget a little
        recalled = torch.einsum("bhk,bhkv->bhv", k[:, t], state)
        wrong_by = beta[:, t, :, None] * (v[:, t] - recalled)
        state = state + k[:, t, :, :, None] * wrong_by[:, :, None, :]  # correct it
        out[:, t] = torch.einsum("bhk,bhkv->bhv", q[:, t], state) / d**0.5  # look it up
    return out, state


def as_used(q, k, heads):
    """q and k as the kernel has to use them if a model hands them over as they are: scaled to
    length 1, and each head of them for heads / key_heads neighbouring heads of v."""
    q, k = (x.double() / (x.double().square().sum(-1, True) + 1e-6).sqrt() for x in (q, k))
    return (x.repeat_interleave(heads // x.shape[2], dim=2) for x in (q, k))


def error(result, exact):
    """Typical error, relative to the typical size of an exact value."""
    return ((result.double() - exact).norm() / exact.norm()).item()


def worst(result, other, tokens=1024):
    """The error of the worst stretch of tokens in any one text, so a fault in one place can't hide."""
    found = [
        error(a, b.double())
        for x, y in zip(result, other)
        for a, b in zip(x.split(tokens), y.to(x.device).split(tokens))
    ]
    return max(found)
