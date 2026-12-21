#!/usr/bin/env python3
"""Generate assets/logo.txt: a truecolor half-block eclipse beside a block-font wordmark.

    python scripts/gen_logo.py

The last line of the artwork holds a `{meta}` placeholder that main.py replaces at startup with
runtime info (model, context size), so keep it in the file.
"""

import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "assets" / "logo.txt"

MOON_W, MOON_H = 24, 13  # cells: 1 col wide, 2 sub-pixel rows tall
GAP = 3
NAME = "SELENICODE"

LIT_HI = (240, 248, 255)  # crescent, lit edge
LIT_LO = (147, 197, 253)  # crescent, away from the light
SHADOW_LIMB = (126, 142, 176)  # where the shadow meets the lit side
SHADOW_DEEP = (56, 66, 94)  # far side of the shadow disc
RIM = (191, 234, 234)  # thin bright limb
STAR = (210, 225, 250)
NAME_LO = (144, 208, 240)
NAME_HI = (240, 240, 240)
META = (150, 162, 186)

# 5 rows; '#' is an inked cell. 4 cols wide (O is 5) so the wordmark stays narrow enough to sit
# beside the moon inside an 80-column terminal, while C / O / D stay distinct.
FONT = {
    "S": ["####", "#   ", "### ", "   #", "####"],
    "E": ["####", "#   ", "### ", "#   ", "####"],
    "L": ["#   ", "#   ", "#   ", "#   ", "####"],
    "N": ["#  #", "## #", "####", "# ##", "#  #"],
    "I": ["####", " ## ", " ## ", " ## ", "####"],
    "C": ["### ", "#   ", "#   ", "#   ", "### "],
    "O": [" ###", "#  #", "#  #", "#  #", " ###"],
    "D": ["### ", "#  #", "#  #", "#  #", "### "],
}

# 4x4 ordered (Bayer) threshold matrix: dithers the gradients so they do not posterize.
BAYER = [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]
DITHER = 0.12


def lerp(a: tuple[int, int, int], b: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))  # type: ignore[return-value]


def fg(rgb: tuple[int, int, int], text: str) -> str:
    return f"\x1b[38;2;{rgb[0]};{rgb[1]};{rgb[2]}m{text}\x1b[39m"


def dithered(t: float, x: int, y: int) -> float:
    """Nudge a gradient parameter by the ordered-dither step for this pixel."""
    return t + ((BAYER[y % 4][x % 4] / 15.0) - 0.5) * DITHER


def inside(x: float, y: float, cx: float, cy: float, r: float) -> bool:
    return (x - cx) ** 2 + (y - cy) ** 2 <= r * r


def moon_rows() -> list[list[tuple[str, tuple[int, int, int] | None]]]:
    """Eclipse as a grid of (char, colour) cells; lit crescent on the left, shadow disc on the right."""
    w, h = MOON_W, MOON_H * 2  # sub-pixel space: x in [0, w), y in [0, h)
    cx, cy, r = w / 2 - 1, h / 2 - 0.5, h / 2 - 1.5  # lit disc, a cell of margin left for the stars
    sx, sy, sr = cx + w * 0.29, h / 2 + 0.5, h / 2 + 0.5  # shadow disc: offset right and down, slightly larger

    def shade(x: float, y: float) -> tuple[str, tuple[int, int, int] | None]:
        lit = inside(x, y, cx, cy, r) and not inside(x, y, sx, sy, sr)
        shadow = inside(x, y, cx, cy, r) and inside(x, y, sx, sy, sr)
        if lit:
            return "", lerp(LIT_HI, LIT_LO, dithered((x - (cx - r)) / (2 * r), int(x), int(y)))
        if shadow:
            # Body of the shadow: bright limb where it meets the light, fading into deep shade.
            t = (x - (sx - sr)) / (2 * sr)
            color = lerp(SHADOW_LIMB, SHADOW_DEEP, dithered(t * 1.35, int(x), int(y)))
            edge = sr - math.hypot(x - sx, y - sy)  # sub-pixels inside the shadow's own limb
            if 0 <= edge < 1.2 and x < sx:  # rim light only on the side facing the crescent
                color = lerp(color, RIM, 1.0 - edge / 1.2)
            return "", color
        return " ", None

    rows = []
    for row in range(MOON_H):
        cells = []
        for x in range(w):
            ct, cc = shade(x, 2 * row)
            cb, cbc = shade(x, 2 * row + 1)
            if cc is not None and cbc is not None:
                cells.append(("█", lerp(cc, cbc, 0.5)))
            elif cc is not None:
                cells.append(("▀", cc))
            elif cbc is not None:
                cells.append(("▄", cbc))
            else:
                cells.append((" ", None))
        rows.append(cells)

    for sx_, sy_, ch in ((MOON_W - 2, 1, "*"), (0, MOON_H - 3, "·"), (MOON_W - 3, MOON_H - 1, "·")):
        if rows[sy_][sx_][1] is None:
            rows[sy_][sx_] = (ch, STAR)
    return rows


def paint_row(cells: list[str], colors: list[tuple[int, int, int] | None]) -> str:
    """Join per-cell glyphs into one ANSI run per colour change (uncoloured gaps stay plain spaces)."""
    out: list[str] = []
    start, prev = 0, colors[0] if colors else None
    for i in range(1, len(colors) + 1):
        cur: object = colors[i] if i < len(colors) else object()  # sentinel flushes the final run
        if cur != prev:
            segment = "".join(cells[start:i])
            out.append(fg(prev, segment) if prev is not None else segment)
            start, prev = i, cur
    return "".join(out)


def name_rows() -> list[str]:
    """NAME in 5-row block capitals, gradient-painted left to right."""
    rows = []
    for band in range(5):
        glyphs = [FONT[ch][band].ljust(4) + " " for ch in NAME]
        line = "".join(glyphs).rstrip()
        cells, colors = [], []
        for x, ch in enumerate(line):
            inked = ch == "#"
            cells.append("█" if inked else " ")
            colors.append(lerp(NAME_LO, NAME_HI, dithered(x / max(1, len(line) - 1), x, band)) if inked else None)
        rows.append(paint_row(cells, colors))
    return rows


def version() -> str:
    match = re.search(r'^version\s*=\s*"([^"]+)"', (ROOT / "pyproject.toml").read_text(), re.MULTILINE)
    return match.group(1) if match else "0.0.0"


def main() -> None:
    grid = moon_rows()
    words = name_rows()
    top = (MOON_H - len(words)) // 2 - 1  # wordmark vertically centred beside the moon, meta line below it

    lines = []
    for row in range(MOON_H):
        left = paint_row([c for c, _ in grid[row]], [c for _, c in grid[row]])
        if top <= row < top + len(words):
            right = words[row - top]
        elif row == top + len(words) + 1:
            right = fg(META, f"v{version()}{{meta}}")
        else:
            right = ""
        lines.append((left + " " * GAP + right).rstrip())

    OUT.write_text("\n".join(lines) + "\n")
    width = max(len(re.sub(r"\x1b\[[0-9;]*m", "", line)) for line in lines)
    print(f"wrote {OUT.relative_to(ROOT)}: {len(lines)} rows, {width} cols wide")


if __name__ == "__main__":
    main()
