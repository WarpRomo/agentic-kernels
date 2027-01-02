"""llama.cpp's Gated DeltaNet for the NPU, step by step as in its OpenVINO backend, so that it can be raced.

Translated from make_gated_delta_net_chunked in ggml/src/ggml-openvino/openvino/op/gated_delta_net.cpp of
https://github.com/ggml-org/llama.cpp (commit 1642219), which has this license:

MIT License, Copyright (c) 2023-2026 The ggml authors. Permission is hereby granted, free of charge, to any person
obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without
restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense,
and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the
following conditions: The above copyright notice and this permission notice shall be included in all copies or
substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE
OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

Its authors use it on a newer NPU, with 16 tokens per chunk unless told otherwise. CHUNK, RUN and COMPILER change the
settings. Ours here: inputs come as [heads, tokens, size], so its first and last transpose aren't needed.
"""

import os

import numpy as np

CS = int(os.environ.get("CHUNK", 16))
TOKENS = [int(n) for n in os.environ.get("RUN", "128,256,1024").split(",")]
HEADS, D = int(os.environ.get("MOST_HEADS", 32)), 128
CONFIG = {"NPU_COMPILER_TYPE": os.environ.get("COMPILER", "PLUGIN")}


def build(op, X, T):
    const = lambda a: op.constant(np.asarray(a, np.float16))  # noqa: E731
    mul, add, sub, exp, N = op.multiply, op.add, op.subtract, op.exp, T // CS
    dot = lambda a, b, ta=False, tb=False: op.matmul(a, b, ta, tb)  # noqa: E731
    shaped = lambda a, *s: op.reshape(a, list(s), False)  # noqa: E731
    size = lambda *s: op.parameter([X, *s], np.float16)  # noqa: E731
    given = [size(T, d) for d in (D, D, D, 1, 1)] + [size(D, D)]
    q, k, v, g, beta = (shaped(a, 1, X * N, CS, d) for a, d in zip(given[:5], (D, D, D, 1, 1)))
    q = mul(q, const(D**-0.5))
    i, j = np.arange(CS)[:, None], np.arange(CS)[None]

    gc_col = dot(const(j <= i), g)
    gc_row = shaped(gc_col, 1, X * N, 1, CS)
    log_decay = op.select(op.constant(j <= i), sub(gc_col, gc_row), const(0.0))
    decay = mul(exp(log_decay), const(j <= i))
    kb, vb = mul(k, beta), mul(v, beta)

    neg_l = mul(mul(mul(dot(kb, k, tb=True), decay), const(j < i)), const(-1.0))
    mask = lambda b: const((i // (2 * b) == j // (2 * b)) & (i // b > j // b))  # noqa: E731
    p, b = add(const(np.eye(CS)), mul(neg_l, mask(1))), 2
    while b < CS:
        p = add(p, dot(dot(p, mul(neg_l, mask(b))), p))
        b *= 2

    gc_exp = exp(gc_col)
    u, w = dot(p, vb), dot(p, mul(kb, gc_exp))
    qg, qk = mul(q, gc_exp), mul(dot(q, k, tb=True), decay)
    gc_last = op.slice(gc_col, [CS - 1], [CS], [1], [2])
    kg, state_decay = mul(k, exp(sub(gc_last, gc_col))), exp(gc_last)

    def chunks(x, rows, columns):
        parts = op.split(shaped(x, X, N, rows * columns), 1, N).outputs()
        return [shaped(part, X, rows, columns) for part in parts]

    s, outs = given[5], []
    for u_, w_, qg_, qk_, kg_, d_ in zip(
        chunks(u, CS, D),
        chunks(w, CS, D),
        chunks(qg, CS, D),
        chunks(qk, CS, CS),
        chunks(kg, CS, D),
        chunks(state_decay, 1, 1),
    ):
        v_new = sub(u_, dot(w_, s))
        outs.append(add(dot(qg_, s), dot(qk_, v_new)))
        s = add(mul(s, d_), dot(kg_, v_new, ta=True))
    return [op.concat(outs, 1) if N > 1 else outs[0], s], given
