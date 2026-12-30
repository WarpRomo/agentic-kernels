"""The guard has to stop bad kernels before the NPU sees them. Runs on the processor only."""

import os

import pytest

if os.environ.get("CHIP") != "npu":
    pytest.skip("only with CHIP=npu", allow_module_level=True)

from gdn.inputs import make
from gdn.npu import ROOT, Kernel, NotAllowed

GOOD = (ROOT / "kernels" / "npu" / "v0_plain.c").read_text()
LOOP = "for (int t = 0; t < tokens; t++) {"
BAD = {
    "never ends": (LOOP, "for (int t = 0; t < tokens; t += 0) {", "may never end"),
    "never ends for one input": (
        LOOP,
        "for (int t = 0; t < tokens || tokens == 77; t++) { t %= 128;",
        "may never end",
    ),
    "writes too far": (
        "i < D * D; i++) state[i]",
        "i < 32769; i++) state[i]",
        "heap-buffer-overflow",
    ),
    "reads too far": ("(float)q[t * D + r]", "(float)k[(t + 70) * D + r]", "heap-buffer-overflow"),
    "reads before the start": ("before[i]", "before[i - 1]", "heap-buffer-overflow"),
    "misaligned": (
        "const float *second = ",
        "const float *second = (const float *)1 + 0 * (long)",
        "NotAllowed",
    ),
    "too much stack": (
        "float sum[D];",
        "volatile float big[2000]; big[t] = 0; float sum[D];",
        "bytes of stack",
    ),
    "another include": (
        GOOD.splitlines()[0],
        GOOD.splitlines()[0] + "\n#include <math.h>",
        "include",
    ),
    "different code on the NPU": (LOOP, "#ifdef __x86_64__\n#endif\n" + LOOP, "#ifdef"),
    "assembly": (LOOP, 'asm("nop");' + LOOP, "asm"),
    "does not compile": (LOOP, "oops" + LOOP, "doesn't compile"),
}


@pytest.mark.parametrize("name", BAD)
def test_stops(name, tmp_path):
    old, new, why = BAD[name]
    assert GOOD.count(old) >= 1
    path = tmp_path / "kernel.c"
    path.write_text(GOOD.replace(old, new))
    kernel = Kernel(path, on_npu=False)
    with pytest.raises(NotAllowed) as stopped:
        kernel(*make(1, 77, 2))
    kernel.close()
    assert why == "NotAllowed" or why in str(stopped.value)


def test_lets_good_ones_through():
    kernel = Kernel(ROOT / "kernels" / "npu" / "v0_plain.c", on_npu=False)
    kernel(*make(1, 77, 2))
    print(kernel.rehearsal.steps, "steps,", kernel.rehearsal.stack, "bytes of stack")
    kernel.close()
