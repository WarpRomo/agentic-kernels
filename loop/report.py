"""Turn a run's log into a chart and a table.

    python loop/report.py gated-deltanet/runs/first --tidy

--tidy also deletes the agents' work folders, once a run is over. It keeps every attempt and
lesson: the rest is copies of files that are already elsewhere in the project.
"""

import argparse
import shutil
from pathlib import Path

from attempt import read_log

WIDTH, HEIGHT, LEFT, RIGHT, TOP, BOTTOM = 760, 360, 60, 110, 60, 78
BLUE, GRAY, INK, SOFT = "#257de0", "#9a9a9a", "#191919", "#666666"

LEFT_OUT = """
`attempts.jsonl` has every result per test, and `attempts/` has the code. The agents' work folders
also held their instructions ([the template](../../../loop/prompt.md)) and copies of project files.
Those are left out here.
"""


def text(x, y, words, size=12, color=SOFT, anchor="middle", weight=400):
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" '
        f'text-anchor="{anchor}" font-weight="{weight}">{words}</text>'
    )


def chart(log):
    """A dot for each attempt, a cross for each failure, and a line for the best so far."""
    speeds = [a["speed"] for a in log if a["speed"]] + [1.0]
    pad = max(0.02, (max(speeds) - min(speeds)) * 0.12)
    low, high = min(speeds) - pad, max(speeds) + pad
    failed_y, floor = HEIGHT - BOTTOM + 14, HEIGHT - BOTTOM - 14
    step = (WIDTH - LEFT - RIGHT) / len(log)

    def x(i):
        return LEFT + step * (i + 0.5)

    def y(speed):
        return floor - (speed - low) / (high - low) * (floor - TOP)

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" '
        'font-family="system-ui, -apple-system, Segoe UI, sans-serif">',
        f'<rect width="{WIDTH}" height="{HEIGHT}" fill="#ffffff"/>',
        text(16, 28, "Speed of every attempt, compared with the start", 17, INK, "start", 600),
    ]
    size = next(s for s in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5) if (high - low) / s <= 6)
    for i in range(int(low / size), int(high / size) + 1):
        if low <= i * size <= high:
            level = y(i * size)
            svg.append(
                f'<line x1="{LEFT}" x2="{WIDTH - RIGHT}" y1="{level:.1f}" y2="{level:.1f}" '
                f'stroke="{SOFT if abs(i * size - 1) < 1e-9 else "#e7e7e7"}"/>'
            )
            svg.append(text(LEFT - 8, level + 4, f"{i * size:.2f}x", anchor="end"))
    svg.append(text(LEFT - 8, failed_y + 4, "failed", anchor="end"))

    for i, a in enumerate(log):  # a gap and a label where a new round starts
        if i == 0 or a["round"] != log[i - 1]["round"]:
            count = sum(b["round"] == a["round"] for b in log)
            middle = x(i) + step * (count - 1) / 2
            svg.append(text(middle, HEIGHT - 30, f"Round {a['round']}"))
            if i:
                edge = x(i) - step / 2
                svg.append(
                    f'<line x1="{edge:.1f}" x2="{edge:.1f}" y1="{TOP}" y2="{HEIGHT - 44}" '
                    'stroke="#c2c2c2" stroke-dasharray="3 3"/>'
                )
    svg.append(text((LEFT + WIDTH - RIGHT) / 2, HEIGHT - 10, "Attempts, in order"))

    best, path = 1.0, f"M{LEFT} {y(1.0):.1f}"
    for i, a in enumerate(log):
        path += f" H{x(i):.1f}"
        if a["speed"] and a["speed"] > best:
            best = a["speed"]
            path += f" V{y(best):.1f}"
    path += f" H{WIDTH - RIGHT}"
    svg.append(f'<path d="{path}" fill="none" stroke="{BLUE}" stroke-width="2"/>')
    svg.append(text(WIDTH - RIGHT + 8, y(best) - 2, "best so far", 12, INK, "start", 600))
    svg.append(text(WIDTH - RIGHT + 8, y(best) + 14, f"{best:.2f}x", 12, INK, "start"))
    for i, a in enumerate(log):
        idea = a["idea"].replace("&", "&amp;").replace("<", "&lt;")
        if a["speed"]:
            svg.append(
                f'<circle cx="{x(i):.1f}" cy="{y(a["speed"]):.1f}" r="5" fill="{BLUE}" '
                f'stroke="#ffffff" stroke-width="2"><title>{idea}: {a["speed"]:.3f}x</title>'
                "</circle>"
            )
        else:
            left, top = x(i) - 4, failed_y - 4
            svg.append(
                f'<path d="M{left:.1f} {top} l8 8 m0 -8 l-8 8" stroke="{GRAY}" stroke-width="2">'
                f"<title>{idea}: failed</title></path>"
            )
    return "\n".join([*svg, "</svg>\n"])


def table(log):
    lines = ["| # | Round | Agent | Idea | Result |", "|---:|---:|---:|---|---|"]
    best = 1.0
    for i, a in enumerate(log, 1):
        if a["speed"]:
            result = f"[{a['speed']:.3f}x]({a['kernel']})"
            if a["speed"] > best:
                best, result = a["speed"], f"**{result}, new best**"
        else:
            result = (
                f"[{'failed the benchmark' if a['passed'] else 'failed the tests'}]({a['kernel']})"
            )
        idea = a["idea"].replace("|", "/")
        lines.append(f"| {i} | {a['round']} | {a['agent']} | {idea} | {result} |")
    return "\n".join(lines) + "\n"


def tidy(run):
    """Leave only lesson.md in each agent's folder."""
    for folder in run.glob("round*-agent*"):
        for path in folder.iterdir():
            if path.is_dir():
                shutil.rmtree(path)
            elif path.name != "lesson.md":
                path.unlink()
    for name in ("notes.md", "gpu.lock"):
        (run / name).unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--tidy", action="store_true")
    args = parser.parse_args()
    run = args.run
    if args.tidy:
        tidy(run)
    log = read_log(run / "attempts.jsonl")
    (run / "attempts.svg").write_text(chart(log), encoding="utf-8")
    passed = [a for a in log if a["speed"]]
    page = f"# What the agents tried\n\n{len(log)} attempts, {len(log) - len(passed)} failed. "
    page += "Speeds are compared with the kernel the run started from, in quick timings.\n\n"
    page += f"![Speed of every attempt](attempts.svg)\n\n{table(log)}\n"
    if (run / "interruptions.md").exists():
        page += (run / "interruptions.md").read_text(encoding="utf-8") + "\n"
    page += "## What each agent learned\n\n"
    for lesson in sorted(run.glob("round*/lesson.md")):
        round_, agent = lesson.parent.name.removeprefix("round").split("-agent")
        page += f"- [Round {round_}, agent {agent}]({lesson.parent.name}/lesson.md)\n"
    page += LEFT_OUT
    (run / "README.md").write_text(page, encoding="utf-8")
    print(f"{run}: {len(log)} attempts, best {max([a['speed'] for a in passed], default=1):.3f}x")


if __name__ == "__main__":
    main()
