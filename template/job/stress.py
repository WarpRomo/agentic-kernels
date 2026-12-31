"""Look for threads that wait for each other forever, or read what isn't ready yet.

A kernel can pass every test and still hang once in a thousand calls, when one thread is late. So
this calls it for a while, also with more threads than cores: then the system stops threads in the
middle of their work all the time. The test that runs this stops it when it hangs.
"""

import itertools
import os
import sys
import time

from job.reference import error, make
from job.run import Kernel


def main(source, seconds=5):
    run, cores = Kernel(source), os.cpu_count()
    cases, began = [make(*size) for size in ((3, 4000), (100, 100), (3000, 500))], time.time()
    for run.threads in itertools.cycle([cores, 2 * cores, 4 * cores]):
        for matrix, vector in cases:
            print(f"{matrix.shape}, {run.threads} threads", flush=True)
            for _ in range(20):
                assert error(run(matrix, vector), matrix, vector) < 2e-6, "wrong only sometimes"
        if time.time() - began > seconds:
            return


if __name__ == "__main__":
    main(sys.argv[1])
