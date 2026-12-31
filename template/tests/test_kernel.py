import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from job.reference import error, make

LIMIT = 2e-6  # a plain 32-bit sum gives about 1e-6 at these sizes


@pytest.mark.parametrize("columns", [1, 2, 7, 8, 9, 31, 32, 33, 1000])
@pytest.mark.parametrize("rows", [1, 3, 65])
def test_sizes(run, rows, columns):
    matrix, vector = make(rows, columns)
    assert error(run(matrix, vector), matrix, vector) < LIMIT


def test_stays_in_bounds(run):
    matrix, vector = make(33, 17)
    room = np.full(33 + 64, 7, np.float32)
    run(matrix, vector, room[32:-32])
    assert (room[:32] == 7).all() and (room[-32:] == 7).all()


def test_nan_stays_in_its_row(run):
    matrix, vector = make(20, 40)
    matrix[3, 5] = np.nan
    assert np.isnan(run(matrix, vector)).nonzero()[0].tolist() == [3]


def test_same_answer_twice(run):
    matrix, vector = make(500, 300)
    assert (run(matrix, vector) == run(matrix, vector)).all()


def test_threads_never_wait_forever(run):
    command = [sys.executable, "-m", "job.stress", str(run.source)]
    root = Path(__file__).resolve().parent.parent
    try:
        done = subprocess.run(command, cwd=root, capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired as late:
        last = (late.stdout or b"").decode().strip().splitlines()[-1:]
        pytest.fail(f"It hangs. Threads may wait for each other. The last call: {last}")
    assert done.returncode == 0, (done.stdout + done.stderr)[-1500:]
