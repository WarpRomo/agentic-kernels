"""Gated DeltaNet as an OpenVINO graph for the NPU: whole blocks of tokens at once, with matrix products.

build(op, heads, tokens) returns the graph for one run, with these inputs and outputs, all FP16:
  in:  q, k, v [heads, tokens, 128], gate (log of the decay), beta [heads, tokens, 1], state [heads, 128, 128]
  out: the output, shaped like v, and the new state
TOKENS lists the lengths of a run. A text takes the longest run that fits, again and again, and the state is
carried from one to the next. A rest too short for any run is filled up with gate = beta = 0, which
changes nothing.
More than HEADS heads are split into groups.

The math of a block of T tokens, S the state before it, w[t] the correction token t writes:
  fade[t, s] = exp(gate[s+1] + ... + gate[t]), what is left at t of something written at s
  w = beta * (v - fade from the start * k S  -  strictly lower part of (k k^T * fade) w)
This is a triangular system (I + N) w = r. Its inverse has entries of at most about 1, as it is made of the
products of (I - beta k k^T), so it's safe in FP16. Then
  out = (fade from the start * q S + lower part of (q k^T * fade) w) / sqrt(128)
  new S = fade over the block * S + (k * fade to the end)^T w
It's the exact method, only in another order.
"""

import numpy as np

# The compiler inside the NPU driver gets some graphs wrong, PLUGIN is OpenVINO's own
TOKENS, HEADS, CONFIG = [16, 64, 128, 1024], 64, {"NPU_COMPILER_TYPE": "PLUGIN"}
BLOCK, INNER = 128, 128  # tokens per block, and per square of the triangular system that is inverted


def block(op, q, k, v, gate, beta, S, heads, T):
    const = lambda a: op.constant(np.asarray(a, np.float16))  # noqa: E731
    part = lambda a, axis, i, j: op.slice(a, [i], [j], [1], [axis])  # noqa: E731
    at, by = np.arange(T)[:, None], np.arange(T)[None]
    mask = lambda a: const(a[None])  # noqa: E731

    # Sum the gates directly for every pair of tokens: all have the same sign, so nothing cancels, as it
    # would in differences of running sums. Column 0 is the fade from the start, column s+1 from token s.
    # exp(-20) is 0 in FP16 already, and the limit keeps the sums finite.
    gate = op.reshape(op.maximum(gate, const(-20.0)), [heads, 1, T], False)
    sums = op.matmul(op.multiply(gate, const((by <= at)[None])),
                     const(np.arange(T)[:, None] >= np.arange(T + 1)[None]), False, False)
    fade = op.exp(sums)
    start, between = part(fade, 2, 0, 1), part(fade, 2, 1, T + 1)
    end = op.reshape(part(between, 1, T - 1, T), [heads, T, 1], False)
    whole = part(start, 1, T - 1, T)

    # N holds how much the correction of an earlier token changes that of a later one.
    # What is above the diagonal of N is left as it is: the corners never read it.
    keys_first = op.concat([k, q], 1)  # one product with k and one with S, for keys and queries together
    alike = op.matmul(keys_first, k, False, True)
    N = op.multiply(op.multiply(part(alike, 1, 0, T), between), beta)
    # Invert only the squares of B tokens on its diagonal, all in one batch: small masks and products
    B = min(INNER, T)
    cut = range(0, T, B)
    few = op.concat([part(part(N, 1, i, i + B), 2, i, i + B) for i in cut], 0) if B < T else N
    lower = mask(by <= at)
    at, by = np.arange(B)[:, None], np.arange(B)[None]
    # First for blocks of 4 tokens: I - N + N^2 - N^3 = (I + N^2) (I - N), as N^4 is 0
    turned = op.transpose(few, [0, 2, 1])
    four = op.multiply(few, mask((by < at) & (by // 4 == at // 4)))
    X = op.subtract(mask(np.eye(B)), four)
    X = op.add(X, op.matmul(op.matmul(four, four, False, False), X, False, False))
    # Then by doubling: the inverse of [A 0; C D] is [A' 0; -D' C A' D'], for all blocks at once.
    # The matrix hardware wants its second matrix transposed, so do that once for all the corners C.
    n = 4
    while n < B:
        corner = mask(((at // n == by // n + 1) & (by // n % 2 == 0)).T)
        left = op.matmul(X, op.multiply(turned, corner), False, True)
        X = op.subtract(X, op.matmul(left, X, False, False))
        n *= 2

    read = op.matmul(keys_first, S, False, False)
    recalled = op.multiply(part(read, 1, 0, T), start)
    r = op.multiply(beta, op.subtract(v, recalled))
    # B tokens after the other: take off what the corrections so far change, then use the square's inverse
    w = None
    for j, i in enumerate(cut):
        rest = part(r, 1, i, i + B) if B < T else r
        if w is not None:
            rest = op.subtract(rest, op.matmul(part(part(N, 1, i, i + B), 2, 0, i), w, False, False))
        now = op.matmul(part(X, 0, j * heads, (j + 1) * heads) if B < T else X, rest, False, False)
        w = now if w is None else op.concat([w, now], 1)
    seen = op.multiply(op.multiply(part(alike, 1, T, 2 * T), between), lower)
    out = op.add(op.multiply(part(read, 1, T, 2 * T), start), op.matmul(seen, w, False, False))
    # The decay of S comes after its products: this NPU's compilers got the other order wrong
    S = op.add(op.multiply(S, whole), op.matmul(op.multiply(k, end), w, True, False))
    return op.multiply(out, const(128**-0.5)), S


def build(op, heads, tokens):
    size = lambda *s: op.parameter([heads, *s], np.float16)  # noqa: E731
    q, k, v = (size(tokens, 128) for _ in range(3))
    gate, beta, state = size(tokens, 1), size(tokens, 1), size(128, 128)
    given = [q, k, v, gate, beta, state]
    # The compiler fails for 2 heads, but not for 4: fill up to a multiple of 4 with copies, and drop them later
    full = -(-heads // 4) * 4
    if full > heads:
        fill = lambda a: op.concat(([a] * 4)[: full // heads] + (  # noqa: E731
            [op.slice(a, [0], [full % heads], [1], [0])] if full % heads else []), 0)
        q, k, v, gate, beta, state = map(fill, given)
    S, outs, T = state, [], min(BLOCK, tokens)
    for t in range(0, tokens, T):
        piece = [op.slice(a, [t], [t + T], [1], [1]) if T < tokens else a for a in (q, k, v, gate, beta)]
        out, S = block(op, *piece, S, full, T)
        outs.append(out)
    results = [op.concat(outs, 1) if len(outs) > 1 else outs[0], S]
    if full > heads:
        results = [op.slice(a, [0], [heads], [1], [0]) for a in results]
    return results, given
