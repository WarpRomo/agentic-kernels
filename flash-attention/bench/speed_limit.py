"""How many TFLOPS this GPU's matrix units can do when nothing else gets in the way."""

import ctypes
import statistics

import torch

from attention.build import ROOT, build, device_arch


def main():
    function = ctypes.CDLL(str(build(ROOT / "bench" / "speed_limit.cu", device_arch()))).speed_limit
    function.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    out = torch.zeros(1, device="cuda")
    blocks = torch.cuda.get_device_properties(0).multi_processor_count * 16
    repeats, results = 4000, []
    for _ in range(25):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        function(out.data_ptr(), repeats, blocks, torch.cuda.current_stream().cuda_stream)
        end.record()
        end.synchronize()
        # 8 warps per block, 32 multiplies per repeat, 16 x 8 x 16 products and sums each
        operations = blocks * 8 * repeats * 32 * 16 * 8 * 16 * 2
        results.append(operations / start.elapsed_time(end) / 1e9)
    results = results[5:]
    print(f"{statistics.median(results):.1f} TFLOPS ({min(results):.1f}-{max(results):.1f})")


if __name__ == "__main__":
    main()
