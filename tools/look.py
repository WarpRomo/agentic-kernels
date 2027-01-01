"""The shared look of our pictures: one drawing, saved as a light and a dark SVG.

    import look

    def draw(c):  # c has the colors: c.ours, c.other, c.ink, c.soft, c.line, c.back
        return [look.title(c, "What the picture says"), look.text(c, 16, 60, "A label")]

    print(look.save("folder/name", 200, draw, "What somebody sees who can't see the picture"))

That writes name-light.svg and name-dark.svg and returns the lines for a README. Only needs Python.
Example: python look.py
"""

from html import escape
from pathlib import Path
from types import SimpleNamespace

WIDTH = 600  # about what GitHub shows, so sizes below are close to what people see
TITLE, LABEL, SMALL = 19, 16, 14  # font sizes. Nothing smaller than SMALL, for phones
SIDE = 16  # empty space at the left and right edge
FONT = "system-ui, -apple-system, Segoe UI, Helvetica, Arial, sans-serif"

# Blue is always ours, grey is what we compare with. `back` is GitHub's own page color.
LIGHT = SimpleNamespace(
    ours="#257de0", other="#8c8c8c", ink="#191919", soft="#5c5c5c", line="#dedede", back="#ffffff"
)
DARK = SimpleNamespace(
    ours="#338ced", other="#858585", ink="#efefef", soft="#a8a8a8", line="#30363d", back="#0d1117"
)


def text(c, x, y, words, size=LABEL, color=None, anchor="start", bold=False):
    """anchor: start, middle or end. color: c.ink (default) or c.soft, never the color of a bar."""
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color or c.ink}" '
        f'text-anchor="{anchor}" font-weight="{600 if bold else 400}">{escape(words)}</text>'
    )


def title(c, words):
    return text(c, SIDE, 30, words, TITLE, bold=True)


def line(c, x1, y1, x2, y2, color=None, width=1, dashed=False):
    dash = ' stroke-dasharray="6 4"' if dashed else ""
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
        f'stroke="{color or c.line}" stroke-width="{width}"{dash}/>'
    )


def dot(c, x, y, color=None, size=5):
    """The ring in the page color keeps dots apart where they touch."""
    return (
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{size}" fill="{color or c.ours}" '
        f'stroke="{c.back}" stroke-width="2"/>'
    )


def box(c, x, y, width, height, color=None, round=4):
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{width:.1f}" height="{height:.1f}" '
        f'rx="{round}" fill="{color or c.ours}"/>'
    )


def bar(c, x, y, length, height=20, color=None):
    """A bar that starts straight at x and ends round."""
    r = min(4, length / 2)
    return (
        f'<path d="M{x:.1f} {y:.1f} h{length - r:.1f} q{r} 0 {r} {r} v{height - 2 * r} '
        f'q0 {r} -{r} {r} h-{length - r:.1f} z" fill="{color or c.ours}"/>'
    )


def speed_bars(heading, rows, end, equal="same speed"):
    """One bar per row: (name, compared with, times as fast). Returns (height, draw) for save()."""
    left, row, top = 262, 52, 74
    height = top + row * len(rows) + 8

    def draw(c):
        def x(value):
            return left + value / end * (WIDTH - left - 62)

        parts = [title(c, heading)]
        for i, (name, rival, value) in enumerate(rows):
            y = top + row * i
            parts += [
                text(c, SIDE, y + 17, name),
                text(c, SIDE, y + 35, rival, SMALL, c.soft),
                bar(c, left, y + 9, x(value) - left),
            ]
        parts.append(line(c, x(1), top - 4, x(1), height - 10, c.ink, 1.5, dashed=True))
        parts.append(text(c, x(1), top - 12, equal, SMALL, c.soft, "middle"))
        for i, (_, _, value) in enumerate(rows):  # on top, clear of the line
            at = max(x(value), x(1) if abs(x(value) - x(1)) < 50 else 0) + 8
            parts.append(text(c, at, top + row * i + 25, number(value), bold=True))
        return parts

    return height, draw


def number(value):
    """Two digits after the point near 1 and below, where one digit would hide the difference."""
    return f"{value:.2f}x" if value < 1.2 else f"{value:.1f}x"


def save(path, height, draw, says):
    """Write both versions of a picture. Returns the lines for a README next to `path`."""
    path = Path(path)
    for name, c in (("light", LIGHT), ("dark", DARK)):
        parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" '
            f'role="img" font-family="{FONT}">',
            f"<title>{escape(says)}</title>",
            f'<rect width="{WIDTH}" height="{height}" fill="{c.back}"/>',
            *draw(c),
            "</svg>\n",
        ]
        file = path.with_name(f"{path.name}-{name}.svg")
        file.write_text("\n".join(parts), encoding="utf-8", newline="\n")
    return readme(path.as_posix(), says)


def readme(path, says):
    """The lines for a README. `path` is the path from the README, without -light.svg."""
    return (
        "<picture>\n"
        f'  <source media="(prefers-color-scheme: dark)" srcset="{path}-dark.svg">\n'
        f'  <img alt="{escape(says)}" src="{path}-light.svg" width="{WIDTH}">\n'
        "</picture>"
    )


if __name__ == "__main__":  # the example, with made-up numbers
    rows = [
        ("First kernel, NVIDIA GPU", "compared with PyTorch", 1.7),
        ("Second kernel, CPU", "compared with PyTorch", 1.02),
        ("Third kernel, NVIDIA GPU", "compared with vLLM", 0.6),
    ]
    height, draw = speed_bars("Example: times as fast as the other kernel", rows, end=2)
    print(save(Path(__file__).parent / "example", height, draw, "Example bars with made-up numbers"))
