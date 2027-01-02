"""OpenVINO's own Gated DeltaNet operation. There's no public way to ask for it: OpenVINO puts it in when it finds a
loop over the tokens that looks like the one in Hugging Face's Qwen3-Next. So this writes exactly that loop.
RUN, MOST_HEADS and COMPILER change the settings."""

import os

import numpy as np

TOKENS = [int(n) for n in os.environ.get("RUN", "128,256,1024").split(",")]
HEADS, D = int(os.environ.get("MOST_HEADS", 32)), 128
CONFIG = {"NPU_COMPILER_TYPE": os.environ.get("COMPILER", "PLUGIN")}


def build(op, heads, tokens):
    import openvino as ov

    F, i32 = np.float16, lambda *x: op.constant(np.asarray(x, np.int32))
    one = lambda x: op.constant(np.asarray(x, np.int64))  # noqa: E731
    given = [op.parameter([heads, tokens, d], F) for d in (D, D, D, 1, 1)]
    given.append(op.parameter([heads, D, D], F))
    q, k, v = (op.unsqueeze(x, one(0)) for x in given[:3])
    gate, beta = (op.reshape(x, [1, heads, tokens], False) for x in given[3:5])
    state = op.unsqueeze(given[5], one(0))
    width = op.convert(op.gather(op.shape_of(k), one(3), one(0)), F)
    q = op.divide(q, op.power(width, op.constant(np.asarray(0.5, F))))

    step = op.parameter([], np.int32)
    sizes = [(1, heads, 1, D)] * 3 + [(1, heads, 1)] * 2
    q_, k_, v_, g_, b_ = (op.parameter(s, F) for s in sizes)
    s_, all_ = op.parameter([1, heads, D, D], F), op.parameter([1, heads, tokens, D], F)
    faded = op.multiply(s_, op.unsqueeze(op.exp(g_), one(-1)))
    key = op.unsqueeze(op.squeeze(k_, one(2)), one(-1))
    known = op.reduce_sum(op.multiply(faded, key), one(-2), False)
    change = op.multiply(op.subtract(op.squeeze(v_, one(2)), known), b_)
    change = op.unsqueeze(change, one(-2))
    new = op.add(faded, op.multiply(key, change))
    asks = op.unsqueeze(op.squeeze(q_, one(2)), one(-1))
    out = op.reduce_sum(op.multiply(new, asks), one(-2), True)
    wrote = op.scatter_update(all_, op.unsqueeze(step, one(0)), out, one(2))
    go = op.constant(np.asarray(True))
    body = ov.Model([go, new, wrote], [step, q_, k_, v_, g_, b_, s_, all_], "body")

    loop = op.loop(i32(tokens), op.constant(np.asarray(True)))
    loop.set_function(body)
    loop.set_special_body_ports([0, 0])
    for inner, outer in zip((q_, k_, v_, g_, b_), (q, k, v, gate, beta)):
        loop.set_sliced_input(inner, outer.output(0), 0, 1, 1, -1, 2)
    loop.set_merged_input(s_, state.output(0), new.output(0))
    empty = op.constant(np.zeros((1, heads, tokens, D), F))
    loop.set_merged_input(all_, empty.output(0), wrote.output(0))
    whole = loop.get_iter_value(wrote.output(0), -1)
    last = loop.get_iter_value(new.output(0), -1)
    return [op.squeeze(whole, one(0)), op.squeeze(last, one(0))], given
