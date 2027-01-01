"""Qwen3.5-0.8B with each Gated DeltaNet kernel: real layer sizes, random weights, the whole model timed.
Only the function that transformers calls for that step changes.

    python -m bench.qwen_model [--output results.json]
"""

import argparse
import json
import random
import time
from pathlib import Path
from statistics import median

import torch
from transformers.models.qwen3_5 import modeling_qwen3_5 as M
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

from bench.bench import environment


def kernels():
    import inspect
    import os
    import sys

    from gdn.build import ROOT

    os.environ["FLA_FLASH_QLA"] = "0"
    sys.path.insert(0, str(ROOT.parent))
    import flash_qla
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as fla

    from agentic_kernels import gated_deltanet

    known = inspect.signature(flash_qla.chunk_gated_delta_rule).parameters

    def flashqla(q, k, v, **more):
        more = {name: x for name, x in more.items() if name in known}  # it refuses all others
        return flash_qla.chunk_gated_delta_rule(q, k, v, **more)

    return {"fla": fla, "flashqla": flashqla, "ours": gated_deltanet}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", nargs="+", type=int, default=[1024, 4096, 16384])
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.manual_seed(0)
    config = Qwen3_5TextConfig(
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
    config._attn_implementation = "sdpa"
    model = M.Qwen3_5ForCausalLM(config).cuda().to(torch.bfloat16).eval()
    ways, results, order = kernels(), [], random.Random()
    for tokens in args.tokens:
        ids = torch.randint(0, 248320, (1, tokens), device="cuda")
        times, answers = {name: [] for name in ways}, {}
        for round_ in range(args.rounds + 2):
            names = list(ways)
            order.shuffle(names)
            for name in names:
                M.torch_chunk_gated_delta_rule = ways[name]
                torch.cuda.synchronize()
                begin = time.perf_counter()
                answers[name] = model(ids, use_cache=True, logits_to_keep=1).logits
                torch.cuda.synchronize()
                if round_ >= 2:
                    times[name].append((time.perf_counter() - begin) * 1e3)
        first = answers["fla"].float()
        apart = {n: ((x.float() - first).norm() / first.norm()).item() for n, x in answers.items()}
        middle = {name: round(median(x), 2) for name, x in times.items()}
        print(tokens, "tokens, ms:", middle, "answers apart from fla's:", apart, flush=True)
        results.append(dict(tokens=tokens, milliseconds=times, apart_from_fla=apart))
    if args.output:
        args.output.write_text(
            json.dumps(dict(environment=environment(), results=results), indent=1)
        )


if __name__ == "__main__":
    with torch.inference_mode():
        main()
