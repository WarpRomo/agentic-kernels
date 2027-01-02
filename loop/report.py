"""Turn a run into a page with a chart, a table and its lessons.

python loop/report.py work/first
"""

import argparse
import sys
from pathlib import Path

import knowledge
from attempt import read_log

sys.path.append(str(Path(__file__).parent.parent / "tools"))
import look  # noqa: E402

WHY = dict(wrong="wrong answers", compile="doesn't compile", timing="failed the benchmark")


def chart(log, path):
    """A dot for each attempt, a cross for each failure, and a line for the best so far.
    Returns the lines for a README."""
    height, left, right, top, bottom = 340, 62, 100, 60, 74
    end = look.WIDTH - right
    speeds = [a["speed"] for a in log if a["speed"]] + [1.0]
    pad = max(0.02, (max(speeds) - min(speeds)) * 0.12)
    low, high = min(speeds) - pad, max(speeds) + pad
    failed, floor = height - bottom + 14, height - bottom - 14
    step = (end - left) / len(log)
    size = next(s for s in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10) if (high - low) / s <= 5)

    def x(i):
        return left + step * (i + 0.5)

    def y(speed):
        return floor - (speed - low) / (high - low) * (floor - top)

    def small(c, x, y, words, anchor="middle"):
        return look.text(c, x, y, words, look.SMALL, c.soft, anchor)

    def draw(c):
        parts = [look.title(c, "Speed of every try, compared with the start")]
        for i in range(int(low / size), int(high / size) + 1):
            if low <= i * size <= high:
                level = y(i * size)
                parts.append(look.line(c, left, level, end, level))
                digits = 0 if size >= 1 else 1 if size >= 0.1 else 2
                parts.append(small(c, left - 8, level + 5, f"{i * size:.{digits}f}x", "end"))
        if len(speeds) <= len(log):
            parts.append(small(c, left - 8, failed + 5, "failed", "end"))
        for i, a in enumerate(log):  # a gap and a label where a new round starts
            if i == 0 or a["round"] != log[i - 1]["round"]:
                count = sum(b["round"] == a["round"] for b in log)
                middle = x(i) + step * (count - 1) / 2
                parts.append(small(c, middle, height - 32, f"Round {a['round']}"))
                if i:
                    edge = x(i) - step / 2
                    parts.append(look.line(c, edge, top, edge, height - 46, dashed=True))
        parts.append(small(c, (left + end) / 2, height - 10, "Tries, in order"))

        best, path = 1.0, f"M{left} {y(1.0):.1f}"
        for i, a in enumerate(log):
            path += f" H{x(i):.1f}"
            if a["kept"]:
                best = a["speed"]
                path += f" V{y(best):.1f}"
        path += f" H{end}"
        parts.append(f'<path d="{path}" fill="none" stroke="{c.ours}" stroke-width="2"/>')
        parts.append(look.text(c, end + 8, y(best) - 1, "best", bold=True))
        parts.append(look.text(c, end + 8, y(best) + 18, f"{best:.2f}x"))
        for i, a in enumerate(log):
            if a["speed"]:
                parts.append(look.dot(c, x(i), y(a["speed"])))
            else:
                parts.append(
                    f'<path d="M{x(i) - 4:.1f} {failed - 4} l8 8 m0 -8 l-8 8" '
                    f'stroke="{c.other}" stroke-width="2"/>'
                )
        return parts

    look.save(path, height, draw, "Speed of every try")
    return look.readme(path.name, "Speed of every try")


def table(log):
    lines = ["| # | Round | Idea | Lessons used | Result |", "|---:|---:|---|---|---|"]
    for a in log:
        if a["speed"]:
            result = f"[{a['speed']:.2f}x]({a['kernel']})"
            if a["kept"]:
                result = f"**{result}, new best**"
            if a.get("hidden") == "FAILED":
                result += ", failed the hidden checks"
        else:
            result = f"[{WHY[a['kind']]}]({a['kernel']})"
        idea = a["idea"].replace("|", "/")
        used = ", ".join(a["lessons"])
        lines.append(f"| {a['number']} | {a['round']} | {idea} | {used} | {result} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run
    log = read_log(run)
    if not log:
        raise SystemExit(f"{run} has no tries to show.")
    picture = chart(log, run / "attempts")
    passed = [a for a in log if a["speed"]]
    page = f"# What the agents tried\n\n{len(log)} attempts, {len(log) - len(passed)} failed. "
    page += "Speeds are compared with the kernel the run started from, in quick timings.\n\n"
    page += f"{picture}\n\n{table(log)}\n"
    page += f"## What the agents learned\n\n{knowledge.write(knowledge.load(run / 'lessons.json'))}"
    (run / "README.md").write_text(page, encoding="utf-8")
    best = ([1.0] + [a["speed"] for a in log if a["kept"]])[-1]
    print(f"{run}: {len(log)} attempts, best {best:.2f}x")


if __name__ == "__main__":
    main()
