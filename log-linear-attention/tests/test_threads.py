"""Threads that wait for each other forever. The work is in lla/stress.py."""

import subprocess
import sys

import pytest

from lla.build import ROOT
from lla.implementations import CHIP


@pytest.mark.skipif(CHIP != "cpu", reason="only a CPU kernel has threads")
def test_threads_never_wait_forever(run):
    command = [sys.executable, "-W", "ignore", "-m", "lla.stress", str(run.source)]
    try:
        done = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=90)
    except subprocess.TimeoutExpired as late:
        last = (late.stdout or b"").decode().strip().splitlines()[-1:]
        pytest.fail(
            f"It hangs, or one call takes over a minute. Threads may wait for each other. {last}"
        )
    assert done.returncode == 0, (done.stdout + done.stderr)[-1500:]
