"""Test and benchmark inputs. All synthetic: none of these are real model outputs."""

import torch


def make_logits(kind: str, rows: int, vocab: int, seed: int = 0, device="cuda"):
    gen = torch.Generator(device).manual_seed(seed)

    def noise():
        return torch.randn(rows, vocab, generator=gen, device=device)

    if kind == "zipf":  # rank^-1.1, as in vLLM's benchmark: top-p keeps 10k+ tokens
        base = -1.1 * torch.arange(1, vocab + 1, device=device).float().log()
        shuffle = torch.rand(rows, vocab, generator=gen, device=device).argsort(-1)
        return base[shuffle]
    if kind == "peaked":  # a confident model: top-p keeps a handful of tokens
        logits = noise() * 2
        ids = torch.randint(vocab, (rows, 8), generator=gen, device=device)
        lift = torch.linspace(24, 17, 8, device=device).expand(rows, 8)
        return logits.scatter_(1, ids, lift)
    if kind == "normal":
        return noise()
    if kind == "bf16":  # rounded to 16 bits, so many exact ties
        return noise().bfloat16().float()
    if kind == "zeros":  # everything ties
        return torch.zeros(rows, vocab, device=device)
    if kind == "huge":  # one forced token
        logits = noise()
        logits[:, 0] = 1e9
        return logits
    if kind == "grammar":  # structured output: only 200 tokens allowed
        rank = torch.rand(rows, vocab, generator=gen, device=device).argsort(-1)
        return noise().masked_fill(rank.argsort(-1) >= 200, float("-inf"))
    if kind == "negative":  # all far below zero
        return noise() - 1000
    raise ValueError(kind)


def make_param(value, rows: int, dtype, device="cuda"):
    """None, one value for every row, or a list repeated down the rows."""
    if value is None:
        return None
    values = value if isinstance(value, (list, tuple)) else [value]
    return torch.tensor([values[i % len(values)] for i in range(rows)], dtype=dtype).to(
        device
    )
