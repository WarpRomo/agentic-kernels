"""Gated DeltaNet over 16 tokens with standard OpenVINO operations only, in two versions.

plain:  token by token, 16 times the same few steps.
blocks: how the tokens affect each other is worked out first, in a 16 x 16 table. Then the memory
        is read and written once, with matrix multiplies.

Each version is written once, for two backends: OpenVINO, and NumPy with every step rounded.
"""

import numpy as np

T, D = 16, 128


class NumPy:
    """Rounds the result of every step to `dtype`. Matrix multiplies add up in 32 bits, or 64."""

    def __init__(self, dtype):
        self.dtype, self.sums = dtype, np.float64 if dtype == np.float64 else np.float32

    def const(self, x):
        return np.asarray(x, self.dtype)

    def add(self, a, b):
        return (a + b).astype(self.dtype)

    def sub(self, a, b):
        return (a - b).astype(self.dtype)

    def mul(self, a, b):
        return (a * b).astype(self.dtype)

    def exp(self, a):
        return np.exp(a).astype(self.dtype)

    def reshape(self, a, shape):
        return a.reshape(shape)

    def rows(self, a, start, end):
        return a[:, start:end]

    def columns(self, a, start, end):
        return a[:, :, start:end]

    def concat(self, xs):
        return np.concatenate(xs, 1)

    def matmul(self, a, b, turn_a=False, turn_b=False):
        a, b = a.astype(self.sums), b.astype(self.sums)
        a, b = (a.swapaxes(1, 2) if turn_a else a), (b.swapaxes(-1, -2) if turn_b else b)
        return (a @ b).astype(self.dtype)


class OpenVINO:
    def __init__(self, dtype):
        from openvino import opset13

        self.op, self.dtype = opset13, dtype

    def const(self, x):
        return self.op.constant(np.asarray(x, self.dtype))

    def add(self, a, b):
        return self.op.add(a, b)

    def sub(self, a, b):
        return self.op.subtract(a, b)

    def mul(self, a, b):
        return self.op.multiply(a, b)

    def exp(self, a):
        return self.op.exp(a)

    def reshape(self, a, shape):
        return self.op.reshape(a, list(shape), False)

    def rows(self, a, start, end):
        return self.op.slice(a, [start], [end], [1], [1])

    def columns(self, a, start, end):
        return self.op.slice(a, [start], [end], [1], [2])

    def concat(self, xs):
        return self.op.concat(xs, 1)

    def matmul(self, a, b, turn_a=False, turn_b=False):
        return self.op.matmul(a, b, turn_a, turn_b)


def plain(x, heads, q, k, v, gate, beta, state):
    """q, k, v: [heads, T, D]. gate (log of the decay), beta: [heads, T, 1]. state: [heads, D, D]."""
    decay, scale, outs = x.exp(gate), x.const(D**-0.5), []
    for t in range(T):
        one = [x.rows(a, t, t + 1) for a in (q, k, v, decay, beta)]
        q1, k1, v1, decay1, beta1 = one
        state = x.mul(state, decay1)  # forget a little
        wrong_by = x.mul(beta1, x.sub(v1, x.matmul(k1, state)))
        state = x.add(state, x.matmul(k1, wrong_by, turn_a=True))  # correct it
        outs.append(x.mul(x.matmul(q1, state), scale))  # look it up
    return x.concat(outs), state


def blocks(x, heads, q, k, v, gate, beta, state):
    t, s = np.arange(T)[:, None], np.arange(T)[None]
    # fade[t, 0]: what is left of the first state at token t. fade[t, s + 1]: of what token s wrote.
    # Every sum of logs is added up on its own. Differences of running sums lose too much in 16 bits.
    ranges = np.array([[a <= i <= b for b in range(T) for a in range(T + 1)] for i in range(T)])
    logs = x.matmul(x.reshape(gate, (heads, 1, T)), x.const(ranges[None]))
    fade = x.reshape(x.exp(logs), (heads, T, T + 1))
    first = x.columns(fade, 0, 1)
    fade = x.mul(x.columns(fade, 1, T + 1), x.const(s <= t))
    # (I + effect) wrong_by = what the first state alone gets wrong
    effect = x.mul(x.mul(beta, fade), x.matmul(k, k, turn_b=True))
    inverse, half = None, 1
    while half < T:  # join neighbouring pieces of the inverse: 1 -> 2 -> 4 -> 8 -> 16
        link = (t // (2 * half) == s // (2 * half)) & (t // half % 2 == 1) & (s // half % 2 == 0)
        link = x.mul(effect, x.const(link))
        if inverse is None:
            inverse = x.sub(x.const(np.eye(T)[None]), link)
        else:
            inverse = x.sub(inverse, x.matmul(x.matmul(inverse, link), inverse))
        half *= 2
    wrong_by = x.matmul(inverse, x.mul(beta, x.sub(v, x.mul(first, x.matmul(k, state)))))
    new = x.matmul(x.mul(fade, x.matmul(q, k, turn_b=True)), wrong_by)
    out = x.mul(x.add(x.mul(first, x.matmul(q, state)), new), x.const(D**-0.5))
    last = x.reshape(x.rows(fade, T - 1, T), (heads, T, 1))
    written = x.matmul(k, x.mul(last, wrong_by), turn_a=True)
    return out, x.add(x.mul(x.rows(first, T - 1, T), state), written)


VERSIONS = dict(plain=plain, blocks=blocks)


def shapes(heads):
    return [(heads, T, D)] * 3 + [(heads, T, 1)] * 2 + [(heads, D, D)]


def openvino_model(version, heads, dtype):
    import openvino as ov

    x = OpenVINO(dtype)
    given = [x.op.parameter(list(s), dtype) for s in shapes(heads)]
    return ov.Model(list(VERSIONS[version](x, heads, *given)), given, version)


def make(heads, seed=0, keep=8.0):
    """The ranges the model uses. All numbers fit in 16 bits, so every precision gets the same ones."""
    r = np.random.default_rng(seed)

    def unit():
        a = r.standard_normal((heads, T, D))
        return a / np.linalg.norm(a, axis=-1, keepdims=True)

    gate = -np.log1p(np.exp(-r.random((heads, T, 1)) * keep))
    beta = 1 / (1 + np.exp(-r.standard_normal((heads, T, 1))))
    given = (
        unit(),
        unit(),
        r.standard_normal((heads, T, D)),
        gate,
        beta,
        r.standard_normal((heads, D, D)),
    )
    return [a.astype(np.float16) for a in given]


def hard(name, heads=2):
    """The hard cases of the project's own tests."""
    q, k, v, gate, beta, state = make(heads, 1, dict(short=0.1, long=20.0).get(name, 8.0))
    if name == "never forgets":
        gate[:] = 0
    if name == "sudden reset":
        gate[:, [0, 5, 8, 15]] = -200
    if name == "repeated key":
        k[:] = k[:, :1]
        q[:] = k
    if name == "repeated, never forgets":
        k[:] = k[:, :1]
        q[:] = k
        gate[:] = 0
        beta[:] = 0.99
    if name == "empty start":
        state[:] = 0
    return [q, k, v, gate, beta, state]


HARD = [
    "random",
    "short",
    "long",
    "never forgets",
    "sudden reset",
    "repeated key",
    "repeated, never forgets",
    "empty start",
]
LIMIT = 0.006  # the same as the CUDA kernels in this project


def exact(given):
    """The project's reference in 64 bits, written out for NumPy. check.sh compares it with the real one."""
    q, k, v, gate, beta, state = (a.astype(np.float64) for a in given)
    out = np.empty_like(v)
    for t in range(T):
        state = state * np.exp(gate[:, t, :, None])
        wrong_by = beta[:, t] * (v[:, t] - np.einsum("hk,hkv->hv", k[:, t], state))
        state = state + k[:, t, :, None] * wrong_by[:, None]
        out[:, t] = np.einsum("hk,hkv->hv", q[:, t], state) / D**0.5
    return out, state


def error(found, right):
    """The larger of the output's and the state's error, relative to the typical size."""
    if not all(np.isfinite(f).all() for f in found):
        return float("inf")
    return max(
        np.linalg.norm(f.astype(np.float64) - r) / np.linalg.norm(r) for f, r in zip(found, right)
    )
