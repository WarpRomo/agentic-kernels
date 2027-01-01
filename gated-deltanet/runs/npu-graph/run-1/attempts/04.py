"""Gated DeltaNet as an OpenVINO graph for the NPU: whole chunks of tokens at once, with a triangular inverse.

build(op, heads, tokens) returns the graph for one run, with these inputs and outputs, all FP16:
  in:  q, k, v [heads, tokens, 128], gate (log of the decay), beta [heads, tokens, 1], state [heads, 128, 128]
  out: the output, shaped like v, and the new state
TOKENS lists the lengths of a run. A text takes the longest run that fits, again and again, and the state is
carried from one to the next. A rest too short for any run is filled up with gate = beta = 0, which
changes nothing.
More than HEADS heads are split into groups.

The math of a chunk. Let fade[t, j] = exp(gate[j+1] + ... + gate[t]), what is left at t of something
written at j, and kept[t] the same for the state S from before the chunk. The corrections W then obey
    W[t] = beta[t] * (V[t] - kept[t] * K[t] S - sum over j < t of fade[t, j] * (K[t] . K[j]) * W[j])
which is (I + L) W = B with L strictly lower triangular. So W = inverse(I + L) B, all in matrix products.
As every token shrinks or keeps the state, the inverse's entries stay below about 1: safe in FP16.

The matrix hardware wants the second factor of a product transposed, so everything is kept in the
orientation that makes each product an a @ b.T: the state as S.T, the corrections as W.T.
"""

import numpy as np

# The compiler inside the NPU driver gets some graphs wrong, PLUGIN is OpenVINO's own
TOKENS, HEADS, CONFIG = [16, 64, 128, 512], 4, {"NPU_COMPILER_TYPE": "PLUGIN"}
# Four heads at a time: with 16 the time per head was longer. Large chunks: a product of 128 x 128 matrices
# takes about as long as one of 64 x 64, and half as many are needed.
CHUNK = 128


def build(op, heads, tokens):
    given = [op.parameter([heads, tokens, d], np.float16) for d in (128, 128, 128, 1, 1)]
    given.append(op.parameter([heads, 128, 128], np.float16))
    n = min(CHUNK, tokens)
    half = lambda x: op.constant(np.asarray(x, np.float16))  # noqa: E731
    shape = lambda a, *s: op.reshape(a, np.array(s, np.int64), False)  # noqa: E731
    turn = lambda a: op.transpose(a, np.array([0, 2, 1]))  # noqa: E731
    times = lambda a, b: op.matmul(a, b, False, True)  # a @ b.T  # noqa: E731
    cut = lambda a, axis, i, j: op.slice(a, [i], [j], [1], [axis])  # noqa: E731

    t, j, s = np.ogrid[:n, :n, :n]
    # Which gates add up to which exponent. Sums, not differences of running sums: those would cancel.
    between = ((s > j) & (s <= t)).reshape(n * n, n)
    before = np.tri(n)
    t, j = t[..., 0], j[..., 0]
    lower = half(j <= t)
    # masks[i] picks the part of L that joins two solved blocks of 2**i tokens, the last one all of L
    masks = [(t >> i + 1 == j >> i + 1) & (t >> i > j >> i) for i in range(n.bit_length() - 1)]
    masks = np.stack([*masks, t > j]).astype(np.float16)
    one = half(np.eye(n)[None])

    # The compiler fails on some numbers of heads (2, for one), so heads of zeros fill up a multiple of 4
    asked, heads = heads, -(-heads // 4) * 4
    q, k, v, gate, beta, state = given
    if heads > asked:
        empty = lambda x: half(np.zeros([heads - asked, *list(x.get_output_shape(0))[1:]]))  # noqa: E731
        q, k, v, gate, beta, state = (op.concat([x, empty(x)], 0) for x in given)

    # exp(-20) = 2e-9 rounds to 0 in FP16 (its smallest number is 6e-8), so this clamp changes no answer.
    # It keeps the sums in range. exp(20) is past the largest number, so the upper end changes nothing either.
    gates = op.clamp(gate, -20.0, 20.0)
    R, outs = turn(state), []
    for a in range(0, tokens, n):
        q1, k1, v1, g1, b1 = (cut(x, 1, a, a + n) for x in (q, k, v, gates, beta))
        g1 = shape(g1, heads, n)
        fade = shape(op.exp(times(g1, half(between))), heads, n, n)
        fade = op.multiply(fade, lower)
        kept = op.exp(times(g1, half(before)))

        # Inverse of I + L: solved blocks of 1, 2, 4... tokens are joined two by two, which turns X into
        # X @ (I - (L between the two) @ X). Y is X.T, computed too as that is cheaper than turning X.
        # X is in no Add, and L is read only once: this compiler gets wrong what MatMul and Add share.
        L = op.multiply(op.multiply(times(k1, k1), fade), b1)
        minus = op.multiply(shape(L, heads, 1, n, n), half(-masks[None]))
        minus = [shape(cut(minus, 1, i, i + 1), heads, n, n) for i in range(len(masks))]
        X = op.add(minus[0], one)
        Y = turn(X)
        for between_blocks in minus[1:-1]:
            join = op.add(times(Y, between_blocks), one)
            X, Y = times(X, join), times(join, X)

        # One Newton step on the whole of it, X @ (2 I - (I + L) @ X), removes what error is left
        X = times(X, op.add(times(Y, op.add(minus[-1], half(-np.eye(n)[None]))), half(2 * np.eye(n)[None])))

        # What the old state gets wrong, then the corrections
        recalled = op.multiply(times(R, k1), shape(kept, heads, 1, n))
        B = op.multiply(op.subtract(turn(v1), recalled), shape(b1, heads, 1, n))
        W = times(B, X)

        # Look up in the old state and in the chunk's own corrections
        old = op.multiply(times(q1, R), shape(kept, heads, n, 1))
        new = times(op.multiply(times(q1, k1), fade), W)
        outs.append(op.multiply(op.add(old, new), half(128**-0.5)))

        # The state after the chunk
        left = cut(fade, 1, n - 1, n)
        R = op.add(
            op.multiply(R, shape(cut(kept, 1, n - 1, n), heads, 1, 1)),
            times(W, op.multiply(turn(k1), left)),
        )
    out = outs[0] if len(outs) == 1 else op.concat(outs, 1)
    results = [out, turn(R)]
    if heads > asked:
        results = [cut(x, 0, 0, asked) for x in results]
    return results, given
