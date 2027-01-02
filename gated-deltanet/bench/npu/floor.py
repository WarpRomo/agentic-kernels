"""How fast could any graph of this kind be? Three graphs for race_chips.py that give no right answers, only times:

empty   takes the same inputs and outputs, and does next to nothing with them: the cost of starting and copying
math    only the seven matrix products that work on blocks needs (without the inverse), nothing between them but one sum
half    our graph for the first half of the tokens only. The rest is passed on

Another method might need fewer products, so `math` is a good guess for a floor, and not a proof.
"""

import runpy
from pathlib import Path

import numpy as np

OURS = runpy.run_path(str(Path(__file__).parents[2] / "kernels" / "npu-graph" / "v1_blocks.py"))
T, TOKENS, HEADS, CONFIG = OURS["T"], OURS["TOKENS"], OURS["HEADS"], OURS["CONFIG"]


def given(op, heads, tokens):
    size = lambda *s: op.parameter([heads, *s], np.float16)  # noqa: E731
    return [size(tokens, d) for d in (128, 128, 128, 1, 1)] + [size(128, 128)]


def empty(op, heads, tokens):
    q, k, v, gate, beta, state = places = given(op, heads, tokens)
    return [op.add(v, beta), op.add(state, op.slice(gate, [0], [1], [1], [1]))], places


def math(op, heads, tokens):
    places = given(op, heads, tokens)
    state, outs = places[5], []
    dot = lambda a, b, ta=False, tb=False: op.matmul(a, b, ta, tb)  # noqa: E731
    for i in range(0, tokens, T):
        q, k, v = (op.slice(a, [i], [i + T], [1], [1]) for a in places[:3])
        wrong_by = dot(dot(k, k, tb=True), dot(k, state))
        outs.append(op.add(dot(q, state), dot(dot(q, k, tb=True), wrong_by)))
        state = dot(k, wrong_by, ta=True)
    return [op.concat(outs, 1), state], places


def half(op, heads, tokens):
    places, some = given(op, heads, tokens), tokens // 2
    block = OURS["block"]
    step = block.__globals__["T"] = min(T, some)  # a run of 128 tokens becomes one block of 64
    state, outs = places[5], []
    for i in range(0, some, step):
        piece = [op.slice(a, [i], [i + step], [1], [1]) for a in places[:5]]
        out, state = block(op, heads, *piece, state)
        outs.append(out)
    block.__globals__["T"] = T
    return [op.concat([*outs, op.slice(places[2], [some], [tokens], [1], [1])], 1), state], places
