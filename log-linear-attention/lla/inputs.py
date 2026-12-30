"""Random inputs in the ranges a model uses: q and k have length 1, weights lie between 0 and 2."""

import torch
import torch.nn.functional as F

from lla.reference import levels_for

D = 64


def make(heads, tokens, keep=8.0, seed=0, device="cpu"):
    """keep: how slowly the past fades. Larger means a longer memory."""
    torch.manual_seed(seed)

    def random(*shape):
        return torch.randn(heads, tokens, *shape, device=device)

    q, k = (F.normalize(random(D), dim=-1).half() for _ in range(2))
    decay = F.logsigmoid(torch.rand(heads, tokens, device=device) * keep)
    weight = torch.rand(heads, tokens, levels_for(tokens), device=device) * 2
    return q, k, random(D).half(), decay, weight
