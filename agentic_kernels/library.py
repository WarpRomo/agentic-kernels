"""Compile a kernel the first time it's needed, and load it."""

import ctypes
import hashlib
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
def _load(project, kernel, arch, defines):
    path = FILES / "flash-attention" / "attention" / "build.py"  # the same file in every project
    spec = importlib.util.spec_from_file_location("agentic_kernels_build", path)
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    if "AGENT_KERNELS_BUILD" not in os.environ:
        build.BUILD = BUILD
    try:
        return ctypes.CDLL(str(build.build(FILES / project / "kernels" / kernel, arch, defines)))
    except (OSError, subprocess.CalledProcessError) as problem:
        raise RuntimeError(f"{kernel} could not be compiled or loaded: {problem}") from problem


def compile_library(source, flags):
    """One C++ file of this folder as a library, compiled again only when something changed."""
    command = [os.environ.get("CXX", "g++"), "-std=c++17", "-O2", "-shared", "-fPIC", str(source)]
    command += flags
    digest = hashlib.sha256(source.read_bytes() + " ".join(command).encode()).hexdigest()[:12]
    folder = Path(os.environ.get("AGENT_KERNELS_BUILD", BUILD))
    target = folder / f"{source.stem}-{digest}.so"
    if not target.exists():
        folder.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix(f".{os.getpid()}.tmp")
        try:
            subprocess.run([*command, "-o", str(partial)], check=True)
        except (OSError, subprocess.CalledProcessError) as problem:
            raise RuntimeError(f"{source.name} could not be compiled: {problem}") from problem
        partial.replace(target)
    return target


def load(project, kernel, arch, defines=()):
    with lock:  # two threads may make the first call at the same time
        return _load(project, kernel, arch, defines)
