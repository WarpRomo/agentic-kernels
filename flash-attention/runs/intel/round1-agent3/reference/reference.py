"""The exact answer: attention in 64-bit floats, written the obvious way."""

import math

import torch


def reference(q, k, v, causal=False):
    """q, k, v: [batch, heads, length, D]. One head at a time, to save memory."""
    out = torch.empty(q.shape, dtype=torch.float64, device=q.device)
    for b in range(q.shape[0]):
        for h in range(q.shape[1]):
            scores = q[b, h].double() @ k[b, h].double().T / math.sqrt(q.shape[-1])
            if causal:
                hidden = torch.ones_like(scores, dtype=torch.bool).triu(1)
                scores.masked_fill_(hidden, -math.inf)
            out[b, h] = scores.softmax(-1) @ v[b, h].double()
    return out


def errors(out, exact):
    """(typical, worst) error, relative to the typical size of an exact value."""
    difference = out.double() - exact
    size = exact.square().mean().sqrt()
    typical = difference.square().mean().sqrt() / size
    return typical.item(), (difference.abs().max() / size).item()
