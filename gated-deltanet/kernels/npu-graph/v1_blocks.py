"""Gated DeltaNet as an OpenVINO graph for the NPU: blocks of 128 tokens, up to eight of them in one graph.

build(op, heads, tokens) returns the graph for one run, with these inputs and outputs, all FP16:
  in:  q, k, v [heads, tokens, 128], gate (log of the decay), beta [heads, tokens, 1], state [heads, 128, 128]
  out: the output, shaped like v, and the new state
TOKENS lists the lengths of a run. A text takes the longest run that fits, again and again, and the state is
carried from one to the next. A rest too short for any run is filled up with gate = beta = 0, which
changes nothing.
More than HEADS heads are split into groups.
"""

import numpy as np

T = 128  # tokens per block
# One run has a fixed cost of about 0.25 ms, so long texts take several blocks per run
TOKENS, HEADS, CONFIG = [T, 2 * T, 8 * T], 32, {"NPU_COMPILER_TYPE": "PLUGIN"}


def block(op, heads, q, k, v, gate, beta, state):
    const = lambda a: op.constant(np.asarray(a, np.float16))  # noqa: E731
    mul, sub, add = op.multiply, op.subtract, op.add
    dot = lambda a, b, ta=False, tb=False: op.matmul(a, b, ta, tb)  # noqa: E731
    columns = lambda a, i, j: op.slice(a, [i], [j], [1], [2])  # noqa: E731
    rows = lambda a, i, j: op.slice(a, [i], [j], [1], [1])  # noqa: E731
    t, s = np.arange(T)[:, None], np.arange(T)[None]
    # fade[t, 0]: what is left of the first state at token t. fade[t, s + 1]: of what token s wrote.
    # Every sum of logs is added up on its own. Differences of running sums lose too much in 16 bits.
    ranges = np.array([[a <= i <= b for b in range(T) for a in range(T + 1)] for i in range(T)])
    logs = dot(op.reshape(gate, [heads, 1, T], False), const(ranges[None]))
    fade = op.reshape(op.exp(logs), [heads, T, T + 1], False)
    first, fade = columns(fade, 0, 1), mul(columns(fade, 1, T + 1), const(s <= t))
    # (I + effect) wrong_by = what the first state alone gets wrong
    effect = mul(mul(beta, fade), dot(k, k, tb=True))
    inverse, half = None, 1
    while half < T:  # join neighbouring pieces of the inverse: 1 -> 2 -> 4 -> ... -> T
        link = (t // (2 * half) == s // (2 * half)) & (t // half % 2 == 1) & (s // half % 2 == 0)
        link = mul(effect, const(link))
        if inverse is None:
            inverse = sub(const(np.eye(T)[None]), link)
        else:
            inverse = sub(inverse, dot(dot(inverse, link), inverse))
        half *= 2
    wrong_by = dot(inverse, mul(beta, sub(v, mul(first, dot(k, state)))))
    new = dot(mul(fade, dot(q, k, tb=True)), wrong_by)
    out = mul(add(mul(first, dot(q, state)), new), const(128**-0.5))
    last = op.reshape(rows(fade, T - 1, T), [heads, T, 1], False)
    written = dot(k, mul(last, wrong_by), ta=True)
    return out, add(mul(rows(first, T - 1, T), state), written)


def build(op, heads, tokens):
    size = lambda *s: op.parameter([heads, *s], np.float16)  # noqa: E731
    given = [size(tokens, d) for d in (128, 128, 128, 1, 1)] + [size(128, 128)]
    state, outs = given[5], []
    for i in range(0, tokens, T):
        piece = [op.slice(a, [i], [i + T], [1], [1]) for a in given[:5]]
        out, state = block(op, heads, *piece, state)
        outs.append(out)
    return [op.concat(outs, 1), state], given
