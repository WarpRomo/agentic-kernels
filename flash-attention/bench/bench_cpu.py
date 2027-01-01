"""Race the CPU kernels against PyTorch's own attention on the same processor.

PyTorch gets the inputs in 32 bits (pytorch) or in 16 (pytorch-fp16), whichever suits it. Our
kernels always take 16 bits, so their time includes turning those into 32.
"""

import time
from pathlib import Path

import torch
import torch.nn.functional as F

from attention import cpu
from bench.race import race


def make(name, inputs, causal):
    if name.startswith("pytorch"):
        inputs = inputs if name.endswith("fp16") else [x.float() for x in inputs]

        def attention():
            return F.scaled_dot_product_attention(*inputs, is_causal=causal)

        def run():
            begin = time.perf_counter()
            attention()
            return (time.perf_counter() - begin) * 1e3

        return run, attention
    name = name.removesuffix(":again")  # the same kernel a second time shows the noise
    source = Path(name) if name.endswith(".cpp") else next(cpu.KERNELS.glob(f"{name}_*.cpp"))
    kernel = cpu.Kernel(source.resolve())

    def run():
        kernel(*inputs, causal)
        return kernel.seconds * 1e3

    return run, lambda: kernel(*inputs, causal)


if __name__ == "__main__":
    torch.set_num_threads(cpu.THREADS)
    names = [line for line in open("/proc/cpuinfo") if line.startswith("model name")]
    about = {"cpu": names[0].partition(":")[2].strip(), "threads": cpu.THREADS}
    race(make, about, ["pytorch", "pytorch-fp16", "v0"], __doc__)
