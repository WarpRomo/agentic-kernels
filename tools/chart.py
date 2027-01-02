"""Draw the pictures in the READMEs from the saved results: python tools/chart.py"""

import json
from pathlib import Path
from statistics import geometric_mean, median

import look
from headlines import FEW, MANY, compared

ROOT = Path(__file__).parent.parent


def speeds(path, ours, rival, keep=lambda case: True):
    """How many times faster ours is than the rival, for every case in a results file."""
    result = []
    for case in json.loads((ROOT / path).read_text())["results"]:
        times = case.get("milliseconds") or case.get("microseconds")
        if rival in times and ours in times and keep(case):
            result.append(median(times[rival]) / median(times[ours]))
    return result


def fastest(path, ours, rivals):
    """The same against the fastest of several rivals in each case."""
    return list(map(min, *(speeds(path, ours, rival) for rival in rivals)))


def chart(path, title, rows, end):
    """One dot per test, one row per rival. The line at 1x means equal speed."""
    left, row, top = 222, 74, 62
    bottom = top + row * len(rows)

    def draw(c):
        def x(value):
            return left + value / end * (look.WIDTH - left - 24)

        parts = [look.title(c, title)]
        for i in range(int(end) + 1):
            parts.append(look.line(c, x(i), top - 8, x(i), bottom))
            parts.append(look.text(c, x(i), bottom + 20, f"{i}x", look.SMALL, c.soft, "middle"))
        parts.append(look.line(c, x(1), top - 8, x(1), bottom, c.ink, 1.5, dashed=True))
        for side, anchor, words in ((-10, "end", "← ours slower"), (10, "start", "ours faster →")):
            parts.append(look.text(c, x(1) + side, bottom + 42, words, look.SMALL, c.soft, anchor))
        for i, (name, detail, values) in enumerate(rows):
            middle = top + row * i + row / 2 - 4
            parts.append(look.text(c, look.SIDE, middle - 2, name))
            parts.append(look.text(c, look.SIDE, middle + 17, detail, look.SMALL, c.soft))
            placed = []
            for value in sorted(values):  # dots that would overlap move up or down
                for shift in (0, -10, 10, -20, 20, -30, 30):
                    spot = (x(value), middle + shift)
                    if all((spot[0] - a) ** 2 + (spot[1] - b) ** 2 > 90 for a, b in placed):
                        break
                placed.append(spot)
                parts.append(look.dot(c, *spot))
        return parts

    look.save(ROOT / path, bottom + 54, draw, title)
    for name, _, values in rows:
        print(f"{path}: {name}: {len(values)} tests, {min(values):.2f}x to {max(values):.2f}x")


def results():
    """The picture at the top of the main README: one bar per kernel and chip."""
    flash = "flash-attention/results/"
    nvidia = flash + "rtx5060-laptop.json"
    starts = json.loads((ROOT / "docs/claims/sampler.json").read_text())  # five fresh starts
    vllm = lambda which: [median(compared(starts, "v2", ["vllm"], which)[0])]  # noqa: E731
    rows = [
        ("Flash Attention, Intel GPU", "compared with PyTorch", speeds(flash + "intel-laptop-gpu-v4.json", "v4", "pytorch-onednn")),
        ("Flash Attention, NVIDIA GPU", "compared with PyTorch", fastest(nvidia, "v3", ["pytorch-flash", "pytorch-cudnn"])),
        ("Gated DeltaNet, NVIDIA GPU", "compared with FlashQLA", speeds("gated-deltanet/results/rtx5060-laptop-v6.json", "v6", "flashqla")),
        ("Sampler, NVIDIA GPU", "vLLM, many tokens kept", vllm(MANY)),
        ("Sampler, NVIDIA GPU", "vLLM, few tokens kept", vllm(FEW)),
    ]
    cpu = flash + "core-ultra-7-cpu.json"
    if (ROOT / cpu).exists():
        rows.insert(1, ("Flash Attention, CPU", "compared with PyTorch", fastest(cpu, "v1", ["pytorch", "pytorch-fp16"])))
    rows = [(name, rival, geometric_mean(values)) for name, rival, values in rows]
    height, draw = look.speed_bars("How fast our kernels are, on average", rows, end=2)
    print(look.save(ROOT / "docs/results", height, draw, "Average speed of our kernels compared with the best public ones"))
    for row in rows:
        print(*row)


def one_trip():
    """The picture of what an agent found: several rows share one trip through memory."""
    says = "Before: every query reads all the data again. After: six queries share one read."

    def draw(c):
        parts = [look.title(c, "Read the data once for several words, not once per word")]
        for left, name, trips in ((look.SIDE, "Before: 6 words, 6 trips", 6), (322, "After: 6 words, 1 trip", 1)):
            parts.append(look.text(c, left, 66, name))
            for i in range(6):
                y = 84 + i * 24
                parts.append(look.box(c, left, y, 16, 16))
                if trips == 6:
                    parts.append(look.line(c, left + 24, y + 8, left + 150, y + 8, c.other, 2))
                    parts.append(f'<path d="M{left + 144} {y + 3} l7 5 l-7 5" fill="none" stroke="{c.other}" stroke-width="2"/>')
            if trips == 1:
                parts.append(f'<path d="M{left + 24} 84 q8 0 8 8 v44 q0 8 8 8 q-8 0 -8 8 v44 q0 8 -8 8" fill="none" stroke="{c.ours}" stroke-width="2"/>')
                parts.append(look.line(c, left + 46, 144, left + 150, 144, c.ours, 3))
                parts.append(f'<path d="M{left + 143} 138 l8 6 l-8 6" fill="none" stroke="{c.ours}" stroke-width="3"/>')
            parts.append(look.box(c, left + 162, 84, 96, 136, c.line))
            parts.append(look.text(c, left + 210, 148, "memory", look.SMALL, c.ink, "middle"))
            parts.append(look.text(c, left + 210, 166, "(slow)", look.SMALL, c.soft, "middle"))
        return parts

    look.save(ROOT / "docs/one-trip", 236, draw, says)


def main():
    results()
    one_trip()
    folder = "flash-attention/results/"
    nvidia, intel = folder + "rtx5060-laptop.json", folder + "intel-laptop-gpu-v4.json"
    cpu = folder + "core-ultra-7-cpu.json"
    chart(
        folder + "chart",
        "Speed compared with PyTorch, one dot per test",
        [
            ("NVIDIA GPU", "PyTorch's Flash kernel", speeds(nvidia, "v3", "pytorch-flash")),
            ("NVIDIA GPU", "PyTorch's cuDNN kernel", speeds(nvidia, "v3", "pytorch-cudnn")),
            ("Intel GPU", "PyTorch", speeds(intel, "v4", "pytorch-onednn")),
        ]
        + ([("CPU", "PyTorch", fastest(cpu, "v1", ["pytorch", "pytorch-fp16"]))] if (ROOT / cpu).exists() else []),
        end=4,
    )
    folder = "gated-deltanet/results/"
    file = folder + "rtx5060-laptop-v6.json"
    if (ROOT / file).exists():
        chart(
            folder + "chart",
            "Speed compared with public kernels, one dot per test",
            [
                ("flash-linear-attention", "its own kernels", speeds(file, "v6", "fla")),
                ("FlashQLA", "by the Qwen team", speeds(file, "v6", "flashqla")),
            ],
            end=3,
        )
    folder = "sampler/results/"
    file, slow = folder + "rtx5060-laptop.json", folder + "rtx5060-laptop-slow-path.json"
    many = speeds(file, "v2", "vllm", lambda case: case["median_tokens_kept"] > 1000)
    few = speeds(file, "v2", "vllm", lambda case: case["median_tokens_kept"] <= 1000)
    forced = speeds(slow, "v2", "vllm", lambda case: "equal" not in case["scenario"])
    chart(
        folder + "chart",
        "Speed compared with vLLM, one dot per test",
        [
            ("Many tokens kept", "about 17,000", many),
            ("Few tokens kept", "3 to 50, the usual case", few),
            ("One token forced", "one huge score", forced),
        ],
        end=2,
    )


if __name__ == "__main__":
    main()
