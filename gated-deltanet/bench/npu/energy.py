"""How much energy the processor package uses, read from Windows' own Energy Meter. Needs no driver and no admin rights.

The package is the whole chip: CPU cores, built-in GPU, NPU and what connects them. Nothing here can tell them apart,
so a number for the NPU also has the work of the CPU that feeds it. Memory and an NVIDIA GPU aren't in it.
"""

import ctypes
import time
from ctypes import wintypes


class Raw(ctypes.Structure):
    _fields_ = [
        ("status", wintypes.DWORD),
        ("time", wintypes.FILETIME),
        ("first", ctypes.c_longlong),
        ("second", ctypes.c_longlong),
        ("multi", wintypes.DWORD),
    ]


class Meter:
    def __init__(self, name="RAPL_Package0_PKG"):
        self.pdh, self.query, self.counter = ctypes.windll.pdh, ctypes.c_void_p(), ctypes.c_void_p()
        self.ok(self.pdh.PdhOpenQueryW(None, None, ctypes.byref(self.query)))
        path = f"\\Energy Meter({name})\\Energy"
        self.ok(self.pdh.PdhAddEnglishCounterW(self.query, path, None, ctypes.byref(self.counter)))

    def ok(self, code):
        if code:
            raise OSError(f"Windows' energy meter can't be read: {code & 0xFFFFFFFF:#x}")

    def joules(self):
        """What has been used since some moment in the past. Only differences mean something."""
        raw = Raw()
        self.ok(self.pdh.PdhCollectQueryData(self.query))
        self.ok(self.pdh.PdhGetRawCounterValue(self.counter, None, ctypes.byref(raw)))
        return raw.first * 3.6e-9  # from picowatt-hours

    def fresh(self):
        """Joules and time right after the meter has moved on. It only does that a few times per second."""
        before = self.joules()
        while (now := self.joules()) == before:
            time.sleep(0.002)
        return now, time.perf_counter()


if __name__ == "__main__":
    meter = Meter()
    for _ in range(3):
        a, start = meter.fresh()
        time.sleep(2)
        b, end = meter.fresh()
        print(f"{(b - a) / (end - start):.2f} watts over {end - start:.2f} s")
