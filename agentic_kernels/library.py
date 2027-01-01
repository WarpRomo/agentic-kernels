"""Compile a kernel the first time it's needed, and load it."""

import ctypes
import importlib.util
import os
import platform
import subprocess
import threading
from functools import cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = HERE / "files" if (HERE / "files").exists() else HERE.parent  # installed, or in the repo
# One folder per computer: the code is made for the processor it was compiled on.
BUILD = Path.home() / ".cache" / "agentic-kernels" / (platform.node() or "here")
lock = threading.Lock()


@cache
def _load(project, kernel, arch):
    path = FILES / project / "attention" / "build.py"
    spec = importlib.util.spec_from_file_location("agentic_kernels_build", path)
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    if "AGENT_KERNELS_BUILD" not in os.environ:
        build.BUILD = BUILD
    try:
        return ctypes.CDLL(str(build.build(FILES / project / "kernels" / kernel, arch)))
    except (OSError, subprocess.CalledProcessError) as problem:
        raise RuntimeError(f"{kernel} could not be compiled or loaded: {problem}") from problem


def load(project, kernel, arch):
    with lock:  # two threads may make the first call at the same time
        return _load(project, kernel, arch)
