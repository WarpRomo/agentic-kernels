"""Draw the chart at the top of each README from the saved results: python tools/chart.py"""

import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).parent.parent
LEFT, WIDTH, ROW, TOP, DOT = 250, 760, 84, 56, 5
FONT = 'font-family="system-ui, -apple-system, Segoe UI, sans-serif"'


def speeds(path, ours, rival, keep=lambda case: True):
    """How many times faster ours is than the rival, for every case in a results file."""
    result = []
    for case in json.loads((ROOT / path).read_text())["results"]:
        times = case.get("milliseconds") or case.get("microseconds")
        if rival in times and ours in times and keep(case):
            result.append(median(times[rival]) / median(times[ours]))
    return result


def chart(path, title, rows, end):
    """One dot per test, one row per rival. The line at 1x means equal speed."""

    def x(value):
        return LEFT + value / end * (WIDTH - LEFT - 30)

    bottom = TOP + ROW * len(rows)
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {bottom + 46}" {FONT}>',
        f'<rect width="{WIDTH}" height="{bottom + 46}" fill="#ffffff"/>',
        f'<text x="16" y="28" font-size="17" font-weight="600" fill="#191919">{title}</text>',
    ]
    for i in range(int(end * 2) + 1):
        value, equal = i / 2, i == 2
        svg.append(
            f'<line x1="{x(value):.1f}" x2="{x(value):.1f}" y1="{TOP - 8}" y2="{bottom}" '
            f'stroke="{"#666666" if equal else "#e7e7e7"}" stroke-width="{1.5 if equal else 1}"/>'
            f'<text x="{x(value):.1f}" y="{bottom + 18}" font-size="12" fill="#666666" '
            f'text-anchor="middle">{value:g}x</text>'
        )
    for side, anchor, text in ((-8, "end", "← ours slower"), (8, "start", "ours faster →")):
        svg.append(
            f'<text x="{x(1) + side:.1f}" y="{bottom + 37}" font-size="12" fill="#666666" '
            f'text-anchor="{anchor}">{text}</text>'
        )
    for i, (name, detail, values) in enumerate(rows):
        middle = TOP + ROW * i + ROW / 2 - 2
        svg.append(
            f'<text x="16" y="{middle - 2}" font-size="14" fill="#191919">{name}</text>'
            f'<text x="16" y="{middle + 15}" font-size="12" fill="#666666">{detail}</text>'
        )
        placed = []
        for value in sorted(values):  # dots that would overlap move up or down
            for shift in (0, -11, 11, -22, 22, -33, 33):
                spot = (x(value), middle + shift * 0.9)
                if all((spot[0] - a) ** 2 + (spot[1] - b) ** 2 > 90 for a, b in placed):
                    break
            placed.append(spot)
            svg.append(
                f'<circle cx="{spot[0]:.1f}" cy="{spot[1]:.1f}" r="{DOT}" fill="#257de0" '
                f'stroke="#ffffff"><title>{value:.2f}x</title></circle>'
            )
    (ROOT / path).write_text("\n".join([*svg, "</svg>\n"]), encoding="utf-8", newline="\n")
    for name, _, values in rows:
        print(f"{path}: {name}: {len(values)} tests, {min(values):.2f}x to {max(values):.2f}x")


def main():
    folder = "flash-attention/results/"
    nvidia, intel = folder + "rtx5060-laptop.json", folder + "intel-laptop-gpu-v4.json"
    chart(
        folder + "chart.svg",
        "Speed compared with PyTorch. Each dot is one test.",
        [
            ("NVIDIA GPU (RTX 5060)", "vs PyTorch's Flash kernel", speeds(nvidia, "v3", "pytorch-flash")),
            ("NVIDIA GPU (RTX 5060)", "vs PyTorch's cuDNN kernel", speeds(nvidia, "v3", "pytorch-cudnn")),
            ("Intel GPU", "in a Core Ultra 7 255HX, vs PyTorch", speeds(intel, "v4", "pytorch-onednn")),
        ],
        end=2.5,
    )
    folder = "gated-deltanet/results/"
    file = folder + "rtx5060-laptop-v5.json"
    if (ROOT / file).exists():
        chart(
            folder + "chart.svg",
            "Speed compared with the public kernels. Each dot is one test.",
            [
                ("flash-linear-attention", "its own Triton kernels", speeds(file, "v5", "fla")),
                ("FlashQLA", "by the Qwen team", speeds(file, "v5", "flashqla")),
            ],
            end=3,
        )
    folder = "sampler/results/"
    file, slow = folder + "rtx5060-laptop.json", folder + "rtx5060-laptop-slow-path.json"
    many = speeds(file, "v2", "vllm", lambda case: case["median_tokens_kept"] > 1000)
    few = speeds(file, "v2", "vllm", lambda case: case["median_tokens_kept"] <= 1000)
    forced = speeds(slow, "v2", "vllm", lambda case: "equal" not in case["scenario"])
    chart(
        folder + "chart.svg",
        "Speed compared with vLLM. Each dot is one test.",
        [
            ("Many tokens kept", "about 17,000", many),
            ("Few tokens kept", "3 to 50, the usual case", few),
            ("One token forced", "one huge score", forced),
        ],
        end=2,
    )


if __name__ == "__main__":
    main()
