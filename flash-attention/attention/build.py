"""Compile a kernel into a shared library: nvcc for NVIDIA, hipcc for AMD, g++ for a CPU.

The same file is in every project, so that each folder works on its own.
"""

import argparse
import hashlib
import os
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = Path(os.environ.get("AGENT_KERNELS_BUILD", ROOT / "build"))


def find_nvcc() -> str:
    if path := shutil.which("nvcc"):
        return path
    try:  # pip install nvidia-cuda-nvcc
        import nvidia
    except ImportError:
        nvidia = None
    for base in list(nvidia.__path__) if nvidia else []:
        for path in sorted(Path(base).glob("cu*/bin/nvcc")):
            return str(path)
    raise RuntimeError("nvcc not found")


def command(source: Path, target: Path, arch: str, defines=()) -> list[str]:
    """arch: sm_120 for an RTX 5060, gfx942 for an MI300X, cpu for the processor we run on."""
    out = [
        *(f"-D{d}" for d in defines),
        "-O3",
        "-std=c++17",
        "-shared",
        "-o",
        str(target),
        str(source),
    ]
    if arch == "cpu":
        return [os.environ.get("CXX", "g++"), "-march=native", "-fopenmp", "-fPIC", *out]
    if arch.startswith("gfx"):
        hipcc = shutil.which("hipcc") or "/opt/rocm/bin/hipcc"
        return [hipcc, "-x", "hip", f"--offload-arch={arch}", "-fPIC", *out]
    number = arch.removeprefix("sm_")
    nvcc = find_nvcc()
    flags = ["-x", "cu", f"-arch=sm_{number}", "-Xcompiler", "-fPIC"]
    # The pip packages have libcudart.so.13 but no plain libcudart.so to link with.
    runtime = sorted(Path(nvcc).parent.parent.glob("lib/libcudart.so.*"))
    if runtime:
        flags += ["-cudart", "none", "-Xlinker", str(runtime[0])]
    else:
        flags += ["-cudart", "shared"]
    return [nvcc, *flags, *out]


def build(source: Path, arch: str, defines=()) -> Path:
    """The library, compiled again only when a source, the arch or the command changes."""
    digest = hashlib.sha256()
    for path in sorted(source.parent.glob("*.h")) + [source]:
        digest.update(path.read_bytes())
    digest.update(" ".join(command(source, Path("out"), arch, defines)).encode())
    target = BUILD / f"{source.stem}-{arch}-{digest.hexdigest()[:12]}.so"
    if not target.exists():
        BUILD.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix(f".{os.getpid()}.tmp")
        subprocess.run(command(source, partial, arch, defines), check=True)
        partial.replace(target)
    return target


def report(source: Path, arch: str) -> str:
    """What the compiler did with the registers: values that don't fit are moved to memory."""
    if arch.startswith("gfx"):
        return ""
    if arch == "cpu":
        lines = subprocess.run(
            ["objdump", "-d", "--no-show-raw-insn", str(build(source, arch))],
            capture_output=True,
            text=True,
        ).stdout.splitlines()
        vectors = [x for x in lines if "%ymm" in x or "%zmm" in x]
        stack = [x for x in vectors if re.search(r"\((%rsp|%rbp)\)", x)]
        return (
            f"{len(stack)} of {len(vectors)} vector instructions use the stack, in the whole file."
        )
    words = command(source, Path(os.devnull), arch)
    words = [x for x in words if x != "-shared"] + ["-cubin", "-Xptxas", "-v"]
    done = subprocess.run(words, capture_output=True, text=True)
    lines = [x.removeprefix("ptxas info    : ").strip() for x in done.stderr.splitlines()]
    names = [x for x in lines if x.startswith("Compiling entry function") or "registers" in x]
    return "\n".join(re.sub(r"Compiling entry function '(\S+)'.*", r"\1:", x) for x in names)


def device_arch() -> str:
    import torch

    props = torch.cuda.get_device_properties(0)
    if torch.version.hip:
        return props.gcnArchName.split(":")[0]
    return f"sm_{props.major}{props.minor}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--arch", required=True)
    parser.add_argument("--report", action="store_true", help="also say what became of registers")
    args = parser.parse_args()
    try:
        path = build(args.source.resolve(), args.arch)
        print(report(args.source.resolve(), args.arch) if args.report else path)
    except subprocess.CalledProcessError:  # the compiler has already said why
        raise SystemExit(1) from None
