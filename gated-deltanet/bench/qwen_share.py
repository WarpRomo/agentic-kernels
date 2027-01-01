"""How much of Qwen3.5-0.8B's time is Gated DeltaNet? Real layer sizes, random weights, FlashQLA's kernel.
Times the model as it is, and with that step for free. The difference is all a faster kernel could ever save.

    python bench/qwen_share.py results/qwen-share.json
"""

import json
import statistics as st
import sys
import time

import torch
from transformers.models.qwen3_5 import modeling_qwen3_5 as M
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
import flash_qla

torch.manual_seed(0)
c = Qwen3_5TextConfig(
    vocab_size=248320,
    hidden_size=1024,
    intermediate_size=3584,
    num_hidden_layers=24,
    num_attention_heads=8,
    num_key_value_heads=2,
    head_dim=256,
    linear_num_key_heads=16,
    linear_num_value_heads=16,
    tie_word_embeddings=True,
    layer_types=["full_attention" if i % 4 == 3 else "linear_attention" for i in range(24)],
    max_position_embeddings=262144,
)
c._attn_implementation = "sdpa"
model = M.Qwen3_5ForCausalLM(c).cuda().to(torch.bfloat16).eval()
slow, one = M.torch_chunk_gated_delta_rule, M.torch_recurrent_gated_delta_rule
calls = [0]


def fast(
    q,
    k,
    v,
    g,
    beta,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
    **kw,
):
    if q.shape[1] == 0:
        return v, initial_state
    calls[0] += 1
    return flash_qla.chunk_gated_delta_rule(
        q,
        k,
        v,
        g=g,
        beta=beta,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
    )


def free(q, k, v, g, beta, initial_state=None, **kw):
    return v, initial_state if initial_state is not None else torch.zeros(
        v.shape[0], v.shape[2], 128, 128, device="cuda"
    )


def use(chunk, single):
    M.torch_chunk_gated_delta_rule, M.torch_recurrent_gated_delta_rule = chunk, single


def timed(f):
    torch.cuda.synchronize()
    b = time.perf_counter()
    f()
    torch.cuda.synchronize()
    return (time.perf_counter() - b) * 1e3


out = {}
with torch.inference_mode():
    for tokens in (1024, 4096, 16384):
        ids = torch.randint(0, 248320, (1, tokens), device="cuda")
        t = {"model": [], "step free": []}
        for r in range(9):
            for name in list(t) if r % 2 else list(t)[::-1]:
                use(fast if name == "model" else free, one)
                ms = timed(lambda: model(ids, use_cache=True, logits_to_keep=1))
                if r > 1:
                    t[name].append(ms)
        a, b = (st.median(t[n]) for n in t)
        out[f"read {tokens}"] = t
        print(
            f"read {tokens}: {a:.1f} ms, step free {b:.1f} ms, share {100 * (a - b) / a:.1f}%; 15% faster kernel makes the model {100 * (a / (b + (a - b) / 1.15) - 1):.2f}% faster",
            flush=True,
        )
    ids = torch.randint(0, 248320, (1, 1024), device="cuda")
    t = {"model": [], "step free": []}
    for r in range(5):
        for name in t:
            use(fast, one)
            cache = model(ids, use_cache=True, logits_to_keep=1).past_key_values
            use(fast, one if name == "model" else free)
            x = ids[:, :1]
            ms = (
                timed(lambda: [model(x, past_key_values=cache, use_cache=True) for _ in range(32)])
                / 32
            )
            if r:
                t[name].append(ms)
    a, b = (st.median(t[n]) for n in t)
    out["write"] = t
    print(
        f"write, per token: {a:.2f} ms, step free {b:.2f} ms, share {100 * (a - b) / a:.1f}%",
        flush=True,
    )
print(
    "FlashQLA calls:",
    calls[0],
    "GPU memory",
    round(torch.cuda.max_memory_allocated() / 2**30, 1),
    "GB",
)
json.dump(out, open(sys.argv[1], "w"), indent=1)
