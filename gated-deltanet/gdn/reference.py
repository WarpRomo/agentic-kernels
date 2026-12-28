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


def error(result, exact):
    """Typical error, relative to the typical size of an exact value."""
    return ((result.double() - exact).norm() / exact.norm()).item()
