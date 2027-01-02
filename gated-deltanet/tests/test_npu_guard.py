"""The guard has to stop bad kernels before the NPU sees them. Runs on the processor only."""

import os

import numpy as np
import pytest

if os.environ.get("CHIP") != "npu":
    pytest.skip("only with CHIP=npu", allow_module_level=True)

from gdn.inputs import make
from gdn.npu import ROOT, Kernel, NotAllowed, lint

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
        "const float *second = (const float *)1 + 0 * (int)",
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
    "assembly": (LOOP, 'asm("nop");' + LOOP, "quotes"),
    "a hidden condition": (LOOP, "%:ifdef __x86_64__\n%:endif\n" + LOOP, "%:"),
    "a condition after a split line": (LOOP, "#\\\nifdef X\n#endif\n" + LOOP, "#ifdef"),
    "code after a comment in quotes": (LOOP, 'const char *s = "//"; ' + LOOP, "quotes"),
    "the size of a pointer": (LOOP, "if (sizeof(void *) == 4) tokens = 9;" + LOOP, "sizeof"),
    "a type with two sizes": (LOOP, "unsigned long x = 0;" + LOOP, "long"),
    "the chip's name": (LOOP, "if (__x86_64__) tokens = 9;" + LOOP, "__x86_64__"),
    "does not compile": (LOOP, "broken" + LOOP, "doesn't compile"),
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


def test_our_own_kernels_are_allowed():
    for path in [*ROOT.glob("kernels/npu/*.c"), *ROOT.glob("runs/npu/attempts/*.c")]:
        if path.name != "01.c":  # that one joins names with ##, and was refused in its run too
            lint(path.read_text(encoding="utf-8"))


class OtherChip:
    """In place of the NPU: the processor's answer, but with a memory rounded differently."""

    def __init__(self, kernel, change):
        self.kernel, self.change, self.seen = kernel, change, []

    def ask(self, job, states, qk, rest, known=None):
        self.seen.append(states.copy())
        outs, finals = Kernel.rehearse(self.kernel, states, qk, rest)
        return outs, self.change(finals), {}


def with_other_chip(path, change):
    kernel, twin = Kernel(path, on_npu=True), Kernel(path, on_npu=False)
    kernel.server = chip = OtherChip(twin, change)
    chip.close = twin.close
    return kernel, chip


def test_each_launch_is_rehearsed_with_the_chips_own_memory():
    kernel, chip = with_other_chip(ROOT / "kernels" / "npu" / "v0_plain.c", lambda x: x * 1.001)
    rehearsed, real = [], kernel.rehearse
    kernel.rehearse = lambda states, qk, rest: (
        rehearsed.append(states.copy()),
        real(states, qk, rest),
    )[1]
    kernel(*make(1, 300, 2))
    kernel.close()
    assert len(chip.seen) == 3
    for states in chip.seen:
        assert any(states.tobytes() == seen.tobytes() for seen in rehearsed)


def test_a_loop_that_depends_on_the_chips_memory_stops_first(tmp_path):
    """Fine with the processor's memory, endless with the chip's: the second launch must not happen."""
    path = tmp_path / "kernel.c"
    path.write_text(
        GOOD.replace(LOOP, "for (int z = 0; before[0] == 12345.0f; z ^= 1) state[0] = 0;" + LOOP)
    )

    def change(memory):
        memory = memory.copy()
        memory[..., 0] = 12345.0
        return memory

    kernel, chip = with_other_chip(path, change)
    with pytest.raises(NotAllowed, match="may never end"):
        kernel(*make(1, 200, 2))
    kernel.close()
    assert len(chip.seen) == 1
