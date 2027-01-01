"""Qwen3.5 from transformers, with the function it uses for Gated DeltaNet and with ours.

    pip install transformers
    python agentic_kernels/example_deltanet.py

A small version with random weights, because only the speed and the difference between the answers
matter here. Without flash-linear-attention installed, transformers uses plain PyTorch for this step,
which is slow. So this shows how to swap it, and isn't a race between kernels.
"""

import time
from statistics import median

import torch
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

from agentic_kernels import gated_deltanet

config = Qwen3_5TextConfig(
    vocab_size=1000,
    hidden_size=1024,
    intermediate_size=3584,
    num_hidden_layers=4,
    num_attention_heads=8,
    num_key_value_heads=2,
    head_dim=256,
    linear_num_key_heads=16,
    linear_num_value_heads=16,
    layer_types=["linear_attention"] * 3 + ["full_attention"],
)


if __name__ == "__main__":
    torch.manual_seed(0)
    model = qwen.Qwen3_5ForCausalLM(config).cuda().bfloat16().eval()
    tokens = torch.randint(0, 1000, (1, 2048), device="cuda")
    functions = {"before": qwen.torch_chunk_gated_delta_rule, "ours": gated_deltanet}
    answers, times = {}, {name: [] for name in functions}
    with torch.inference_mode():
        for turn in range(7):
            for name, function in functions.items():
                qwen.torch_chunk_gated_delta_rule = function  # the only change
                torch.cuda.synchronize()
                begin = time.perf_counter()
                answers[name] = model(tokens, use_cache=True).logits.float()
                torch.cuda.synchronize()
                if turn >= 2:  # the first turns warm up
                    times[name].append((time.perf_counter() - begin) * 1e3)
    apart = (answers["ours"] - answers["before"]).norm() / answers["before"].norm()
    print(f"Before: {median(times['before']):.0f} ms for the whole model")
    print(f"Ours:   {median(times['ours']):.0f} ms")
    print(f"The answers differ by {apart:.2%}, in 16-bit floats.")
