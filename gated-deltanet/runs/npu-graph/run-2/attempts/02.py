"""Gated DeltaNet as an OpenVINO graph for the NPU: blocks of 64 tokens, each solved with a few big MatMuls.

build(op, heads, tokens) returns the graph for one run, with these inputs and outputs, all FP16:
  in:  q, k, v [heads, tokens, 128], gate (log of the decay), beta [heads, tokens, 1], state [heads, 128, 128]
  out: the output, shaped like v, and the new state
TOKENS lists the lengths of a run. A text takes the longest run that fits, again and again, and the state is
carried from one to the next. A rest too short for any run is filled up with gate = beta = 0, which
changes nothing.
More than HEADS heads are split into groups.

The math, for one block that starts with state S. D[t, s] is the decay from just after token s to token t,
P[t] the decay from the start of the block to t, and F[s] = D[last, s]. The corrections W [T, 128] solve
    W[t] = beta[t] * (v[t] - P[t] * k[t] S - sum over s < t of (k[t].k[s]) D[t, s] W[s])
which is (I + N) W = beta * (v - P * k S) with N[t, s] = beta[t] (k[t].k[s]) D[t, s] below the diagonal. So
    M = inverse(I + N)
    W = M (beta v) - (M (beta P k)) S
    output = (P q) S + ((q k') * D) W        (times 128**-0.5)
    new S  = P[last] S + (F k)' W
Everything except S, v and W is known before the first block runs, so it is made for all blocks at once.
"""

import numpy as np

# The compiler inside the NPU driver gets some graphs wrong, PLUGIN is OpenVINO's own
TOKENS, HEADS, CONFIG = [16, 128, 1024], 16, {"NPU_COMPILER_TYPE": "PLUGIN"}
BLOCK = 64


def build(op, heads, tokens):
    T = min(BLOCK, tokens)
    blocks = tokens // T
    n = heads * blocks
    size = lambda *s: op.parameter([heads, *s], np.float16)  # noqa: E731
    q, k, v = (size(tokens, 128) for _ in range(3))
    gate, beta, state = size(tokens, 1), size(tokens, 1), size(128, 128)
    const = lambda a: op.constant(np.asarray(a, np.float16))  # noqa: E731
    shape = lambda a, *s: op.reshape(a, op.constant(np.array(s, np.int64)), False)  # noqa: E731
    turn = lambda a: op.transpose(a, op.constant(np.array([0, 2, 1])))  # noqa: E731
    # The hardware wants the second matrix with its rows as weights: every product is a b'
    times = lambda a, b: op.matmul(a, b, False, True)  # noqa: E731

    # Scales the rows of a. With the rows as channels this runs on the matrix hardware, otherwise on the
    # small cores, which are several times slower.
    def scale(a, by, *to):
        return shape(op.multiply(shape(a, -1, to[-1]), shape(by, -1, 1)), *to)

    def cut(a, axis, start, stop):
        return op.slice(a, [start], [stop], [1], [axis])

    kb, qb = shape(k, n, T, 128), op.multiply(shape(q, n, T, 128), const(128**-0.5))

    # All decays at once: their logs are sums of gates, so one MatMul with a constant 0/1 matrix. Column 0
    # is P, column s + 1 is D[:, s]. Above the diagonal the log is -100, which exp turns into 0.
    # exp(-20) is already 0 in FP16, so clamping there changes nothing and keeps the sums in range.
    t, s, i = np.ogrid[:T, -1:T, :T]
    sums = ((s < i) & (i <= t)).reshape(T * (T + 1), T)
    above = np.where(s > t, -100, 0)[..., 0]
    logs = op.matmul(op.maximum(shape(gate, n, T), const([[-20]])), const(sums), False, True)
    decays = op.exp(op.add(shape(logs, n, T, T + 1), const(above[None])))
    P, D = cut(decays, 2, 0, 1), cut(decays, 2, 1, T + 1)
    F, P_last = cut(D, 1, T - 1, T), cut(P, 1, T - 1, T)

    kk = op.multiply(times(kb, kb), D)
    qk = op.multiply(times(qb, kb), D)

    # inverse(I + N), with blocks 4 times larger each round. X is the inverse of the diagonal blocks of size h,
    # and N_h the part of N that joins 4 neighbours. With Y = X N_h, of which the 4th power is 0, the next
    # inverse is (1 - Y + Y Y - Y Y Y) X = Z + Y Y Z, where Z = X - Y X. Everything stays about as small as
    # the true inverse, unlike with high powers of N, which could grow without limit.
    N = scale(kk, op.negative(beta), n, T, T)
    r, c = np.ogrid[:T, :T]
    mul = lambda a, b: op.matmul(a, b, False, False)  # noqa: E731
    X, h = None, 1
    while h < T:
        joins = (r // (4 * h) == c // (4 * h)) & (r // h > c // h)
        part = op.multiply(N, const(joins[None]))  # minus N_h
        Y = part if X is None else mul(X, part)
        Z = op.add(Y, const(np.eye(T)[None])) if X is None else op.add(X, mul(Y, X))
        X = op.add(Z, mul(Y, mul(Y, Z))) if 2 * h < T else Z  # with only 2 neighbours Y Y is 0
        h *= 4

    # Two matrices per block hold all of the above. The state is kept as S', so that no product needs a turn:
    #   W' = [S' (beta v)'] A'   and   [output' S'] = [S' W'] B'
    faded_k = scale(kb, op.multiply(beta, shape(P, heads, tokens, 1)), n, T, 128)
    A = op.concat([op.negative(times(X, turn(faded_k))), X], 2)
    out_rows = op.concat([scale(qb, P, n, T, 128), qk], 2)
    # P[last] on a diagonal, as a product with a constant: that runs on the matrix hardware
    fade = op.matmul(shape(P_last, n, 1), const(np.eye(128).reshape(-1, 1)), False, True)
    state_rows = op.concat([shape(fade, n, 128, 128), turn(scale(kb, F, n, T, 128))], 2)
    B = op.concat([out_rows, state_rows], 1)

    A, B = shape(A, heads, blocks, T, 128 + T), shape(B, heads, blocks, T + 128, 128 + T)
    v_turned, S, outs = turn(scale(v, beta, heads, tokens, 128)), turn(state), []
    for b in range(blocks):
        pick = lambda a: shape(cut(a, 1, b, b + 1), heads, -1, 128 + T)  # noqa: B023, E731
        W = times(op.concat([S, cut(v_turned, 2, b * T, b * T + T)], 2), pick(A))
        both = times(op.concat([S, W], 2), pick(B))
        outs.append(cut(both, 2, 0, T))
        S = cut(both, 2, T, T + 128)
    out = op.concat(outs, 2) if blocks > 1 else outs[0]
    return [turn(out), turn(S)], [q, k, v, gate, beta, state]
