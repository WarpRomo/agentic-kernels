"""Gated DeltaNet as an OpenVINO graph for the NPU: the formula as it stands, one token after the other.

build(op, heads, tokens) returns the graph for one run, with these inputs and outputs, all FP16:
  in:  q, k, v [heads, tokens, 128], gate (log of the decay), beta [heads, tokens, 1], state [heads, 128, 128]
  out: the output, shaped like v, and the new state
TOKENS lists the lengths of a run. A text takes the longest run that fits, again and again, and the state is
carried from one to the next. A rest too short for any run is filled up with gate = beta = 0, which
changes nothing.
More than HEADS heads are split into groups.
"""

import numpy as np

# The compiler inside the NPU driver gets some graphs wrong, PLUGIN is OpenVINO's own
TOKENS, HEADS, CONFIG = [16], 64, {"NPU_COMPILER_TYPE": "PLUGIN"}


def build(op, heads, tokens):
    size = lambda *s: op.parameter([heads, *s], np.float16)  # noqa: E731
    q, k, v = (size(tokens, 128) for _ in range(3))
    gate, beta, state = size(tokens, 1), size(tokens, 1), size(128, 128)
    row = lambda a, t: op.slice(a, [t], [t + 1], [1], [1])  # noqa: E731
    S, outs = state, []
    for t in range(tokens):
        q1, k1, decay = row(q, t), row(k, t), op.exp(row(gate, t))
        # The decay comes after the products. A state that is scaled first and then used in both a
        # MatMul and an Add gave wrong answers on this NPU, with both compilers.
        recalled = op.multiply(op.matmul(k1, S, False, False), decay)
        wrong_by = op.multiply(row(beta, t), op.subtract(row(v, t), recalled))
        old = op.multiply(op.matmul(q1, S, False, False), decay)
        new = op.multiply(op.matmul(q1, k1, False, True), wrong_by)
        outs.append(op.multiply(op.add(old, new), op.constant(np.float16(128**-0.5))))
        S = op.add(op.multiply(S, decay), op.matmul(k1, wrong_by, True, False))
    return [op.concat(outs, 1), S], [q, k, v, gate, beta, state]
