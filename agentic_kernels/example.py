"""A small language model, once with PyTorch's attention and once with ours.

    python agentic_kernels/example.py                  # on the CPU, in float16
    python agentic_kernels/example.py cpu bfloat16
    python agentic_kernels/example.py xpu              # on an Intel GPU

The weights are random, because only the speed and the difference between the answers matter here.
"""

import sys
import time
from statistics import median

import torch
from torch import nn
from torch.nn.functional import scaled_dot_product_attention

from agentic_kernels import flash_attention


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads, self.attention = heads, scaled_dot_product_attention
        self.qkv, self.out = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.mlp = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)

    def forward(self, x):
        batch, length, width = x.shape
        q, k, v = (
            part.view(batch, length, self.heads, -1).transpose(1, 2)
            for part in self.qkv(self.norm1(x)).chunk(3, dim=-1)
        )
        y = self.attention(q, k, v, is_causal=True)
        x = x + self.out(y.transpose(1, 2).reshape(batch, length, width))
        return x + self.mlp(self.norm2(x))


def run(model, attention, x):
    for block in model:
        block.attention = attention  # the only change
    begin = time.perf_counter()
    answer = model(x)
    answer[-1, -1, -1].item()  # a GPU works later than Python, so wait for the answer
    return answer, (time.perf_counter() - begin) * 1e3


if __name__ == "__main__":
    device, dtype = (sys.argv[1:] + ["cpu", "float16"][len(sys.argv) - 1 :])[:2]
    dtype = getattr(torch, dtype)
    torch.manual_seed(0)
    model = nn.Sequential(*(Block(width=768, heads=12) for _ in range(4)))
    model = model.to(dtype).eval().to(device)
    x = torch.randn(1, 2048, 768).to(dtype).to(device)
    answers, times = {}, {scaled_dot_product_attention: [], flash_attention: []}
    with torch.inference_mode():
        for turn in range(22):
            for attention, found in times.items():
                answers[attention], took = run(model, attention, x)
                if turn >= 2:  # the first turns warm up
                    found.append(took)
    before, after = (x.cpu().float() for x in answers.values())
    slow, fast = (median(x) for x in times.values())
    apart = (after - before).abs().mean() / before.abs().mean()
    print(f"PyTorch's attention: {slow:.0f} ms for the whole model")
    print(f"Ours:                {fast:.0f} ms, {slow / fast:.2f}x as fast")
    print(f"The answers differ by {apart:.2%} on average, in 16-bit floats.")
