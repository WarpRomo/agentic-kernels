"""Wait until the computer is quiet, because a game or a big build makes every timing wrong.

It looks at the processor and at NVIDIA GPUs. AGENT_KERNELS_BUSY can add a command that prints a
percentage, for what can't be seen from here, like the Windows side of WSL.
"""

import os
import subprocess
import time

ASIDE = 15  # seconds without the lock before it looks again
MOST = {"processor": 15, "GPU": 25, "computer": 20}  # percent in use. An idle desktop is below
MOST["processor"] = max(15, 120 / (os.cpu_count() or 1))  # one busy core of four is no game
TELL = 600  # seconds between two messages while it waits
FREE = [0.0]  # seconds of this program that were waiting, or a timing that didn't count


def number(command):
    """The largest number a command prints, or None if it can't say."""
    try:
        done = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=30)
        return max(float(x) for x in done.stdout.split())
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def processor(seconds=1.0):
    """How much of all cores is in use, in percent."""

    def ticks():
        with open("/proc/stat") as file:
            found = [int(x) for x in file.readline().split()[1:9]]
        return sum(found), found[3] + found[4]  # all, idle

    (all_before, idle_before) = ticks()
    time.sleep(seconds)
    (all_after, idle_after) = ticks()
    return 100 * (1 - (idle_after - idle_before) / max(1, all_after - all_before))


def busy():
    """What is in use too much right now, in words, or None."""
    uses = {"processor": processor()}
    uses["GPU"] = number("nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits")
    if command := os.environ.get("AGENT_KERNELS_BUSY"):
        uses["computer"] = number(command)
    over = [f"{name} {use:.0f}%" for name, use in uses.items() if use and use > MOST[name]]
    return ", ".join(over) or None


def wait(looks=8, pause=2, aside=None):
    """Wait until it stays quiet for a while: a game uses little for a few seconds now and then.
    aside() lets go of the lock until its block ends, so others can work while this one waits."""
    seen, told = 0, 0
    while seen < looks:
        if what := busy():
            seen = 0
            if not told or time.time() - told > TELL:
                print(f"In use: {what}. Waiting, because times would be wrong.", flush=True)
                told = time.time()
            if aside:
                with aside():
                    time.sleep(ASIDE)
                continue
        else:
            seen += 1
        if seen < looks:
            time.sleep(pause)


def undisturbed(timing, looks=5, pause=2, aside=None):
    """Run timing() when it's quiet, and again if something else turned up before it ended."""
    began = time.time()
    while True:
        wait(looks=3, aside=aside)
        start = time.time()
        result = timing()
        took = time.time() - start
        for _ in range(looks):  # our own work needs a moment to fade
            if not busy():
                FREE[0] += time.time() - began - took
                return result
            time.sleep(pause)
        print("Something else started, so these times don't count.", flush=True)
        if aside:
            with aside():
                time.sleep(ASIDE)
