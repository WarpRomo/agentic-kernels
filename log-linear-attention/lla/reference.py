"""The exact answer: Log-Linear Attention in 64-bit floats, written the obvious way.

For every head and every token t:

    out[t] = sum over s <= t of  weight[t, level(t, s)] * fade(t, s) * (q[t] . k[s]) * v[s]

    level(t, s) = how many bits the number (t xor s) has. 0 for the token itself.
    fade(t, s)  = exp(decay[s + 1] + ... + decay[t]), so the token itself doesn't fade.

There is no softmax. So a group of past tokens can be summed up once in a D x D table, the sum of
k[s]^T v[s], and read with q later. That is what makes it cheap: the tokens that share a level are
neighbours, and level n holds 2^(n - 1) of them. A model keeps one table per level. Before token t,
with z = the number of zero bits at the end of t, tables 0 to z are added up into table z + 1 and
emptied. Then all tables fade by exp(decay[t]), and k[t]^T v[t] becomes table 0.

From "Log-Linear Attention", https://arxiv.org/abs/2506.04761, with the simple decay of Mamba-2.
"""

import torch


def levels_for(tokens):
    return max(tokens - 1, 0).bit_length() + 1


def level_table(tokens, device=None):
    """[tokens, tokens]: the level of token s, seen from token t."""
    t = torch.arange(tokens, device=device)
    different, level = t[:, None] ^ t[None], torch.zeros(tokens, tokens, dtype=int, device=device)
    for bit in range(levels_for(tokens) - 1):
        level[different >= 1 << bit] = bit + 1
    return level


def direct(q, k, v, decay, weight, dtype):
    """q, k, v: [heads, tokens, D]. decay: [heads, tokens], logarithms, never above 0.
    weight: [heads, tokens, levels]. One head at a time, to save memory."""
    heads, tokens, _ = q.shape
    level = level_table(tokens, q.device)
    out = torch.empty(q.shape, dtype=dtype, device=q.device)
    for h in range(heads):
        total = decay[h].double().cumsum(0)  # the differences need all 64 bits
        fade = (total[:, None] - total[None]).tril().exp().to(dtype)
        scores = q[h].to(dtype) @ k[h].to(dtype).T
        out[h] = (scores * fade * weight[h].to(dtype).gather(1, level)).tril() @ v[h].to(dtype)
    return out


def reference(q, k, v, decay, weight):
    return direct(q, k, v, decay, weight, torch.float64)


def error(out, exact):
    """Typical error of the worst head, relative to the typical size of that head's values."""
    wrong = (out.double() - exact).flatten(1).norm(dim=1)
    return (wrong / exact.flatten(1).norm(dim=1).clamp_min(1e-30)).max().item()
