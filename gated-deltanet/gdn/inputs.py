"""Random inputs in the ranges the model uses: q and k have length 1, beta is a sigmoid."""

import os

import torch
import torch.nn.functional as F


DEVICE = "cpu" if os.environ.get("CHIP") == "npu" else "cuda"


def make(batch, tokens, heads, keep=8.0, seed=0, d=128):
    """keep: how slowly the state fades. Larger means a longer memory."""
    torch.manual_seed(seed)

    def random(*shape):
        return torch.randn(batch, tokens, heads, *shape, device=DEVICE)

    q, k = (F.normalize(random(d), dim=-1).bfloat16() for _ in range(2))
    gate = F.logsigmoid(torch.rand(batch, tokens, heads, device=DEVICE) * keep)
    return q, k, random(d).bfloat16(), gate, random().sigmoid().bfloat16()
