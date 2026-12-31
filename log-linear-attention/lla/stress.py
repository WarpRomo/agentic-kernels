"""Look for threads that wait for each other forever, or that read what isn't ready yet.

    CHIP=cpu python -m lla.stress <kernel>

A kernel can pass every test and still hang once in a thousand calls, when one thread is late at the
wrong moment. So this calls it for a while, also with more threads than cores: then the system
stops threads in the middle of their work all the time. tests/test_threads.py runs it, and stops it
when it hangs.
"""

import itertools
import os
import sys
import time

from lla import implementations
from lla.inputs import make
from lla.reference import error, reference

# (heads, tokens): few long heads, where threads share tables, and many short ones
SIZES = [(1, 8192), (4, 8192), (3, 4096), (16, 4096), (16, 1024), (40, 700)]


def main(kernel, seconds=12):
    run, cores = implementations.get(kernel), os.cpu_count()
    cases = []
    for heads, tokens in SIZES:
        inputs = make(heads, tokens, device="cpu")
        cases.append((inputs, reference(*(x[:1] for x in inputs))))
    began, calls = time.perf_counter(), 0
    for threads in itertools.cycle([cores, 2 * cores, 4 * cores, max(2, cores // 3)]):
        implementations.THREADS = threads
        for inputs, exact in cases:
            heads, tokens, _ = inputs[0].shape
            print(f"call {calls}: {heads} heads, {tokens} tokens, {threads} threads", flush=True)
            for _ in range(20):
                out, calls = run(*inputs), calls + 1
                assert error(out[:1], exact) < 0.003, "wrong only sometimes: threads race"
                if time.perf_counter() - began > seconds:
                    return print(f"{calls} calls, no trouble")


if __name__ == "__main__":
    main(sys.argv[1])
