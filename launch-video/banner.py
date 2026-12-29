#!/usr/bin/env python3
"""Render the SciMetal 0.1.1 release banner (3200x1800 PNG, 16:9).

Same paper-and-ink system as the launch video (render.py). The chart reads the
saved M1 Ultra measurements in bench/results/m1-ultra/ndimage_morphology.json,
so every bar and label on it comes from a real run.

Usage:
  python3 banner.py            # writes scimetal-0.1.1-banner.png
"""
import json
import os
from functools import lru_cache

from PIL import Image, ImageDraw, ImageFont

from render import ACCENT, BG, GREY, INK, MONO, MUTED, SANS, TRACK

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.join(HERE, "..", "bench", "results", "m1-ultra", "ndimage_morphology.json")
OUT = os.path.join(HERE, "scimetal-0.1.1-banner.png")

W, H = 1600, 900      # layout units
SCALE = 2             # output pixels per unit (3200x1800)
SS = 2                # extra supersampling for antialiased shapes
K = SCALE * SS
HAIR = (205, 199, 188)

L, R = 96, 1504       # outer margins
SPLIT = 776           # left column ends, chart begins


@lru_cache(maxsize=None)
def F(kind, size, weight="Regular"):
    f = ImageFont.truetype(SANS if kind == "sans" else MONO, round(size * K))
    f.set_variation_by_name(weight)
    return f


class Canvas:
    def __init__(self):
        self.im = Image.new("RGB", (W * K, H * K), BG)
        self.d = ImageDraw.Draw(self.im)

    def text(self, x, y, s, f, fill, anchor="ls", tnum=False):
        self.d.text((x * K, y * K), s, font=f, fill=fill, anchor=anchor,
                    features=["tnum"] if tnum else None)

    def width(self, s, f, tnum=False):
        return self.d.textlength(s, font=f, features=["tnum"] if tnum else None) / K

    def rect(self, x0, y0, x1, y1, fill):
        self.d.rectangle((round(x0 * K), round(y0 * K), round(x1 * K) - 1, round(y1 * K) - 1), fill=fill)

    def hline(self, x0, x1, y, fill=HAIR, w=1.0):
        self.rect(x0, y - w / 2, x1, y + w / 2, fill)

    def vline(self, x, y0, y1, fill=HAIR, w=1.0):
        self.rect(x - w / 2, y0, x + w / 2, y1, fill)

    def wrap(self, x, y, s, f, fill, width, leading):
        line = ""
        for word in s.split():
            trial = f"{line} {word}".strip()
            if line and self.width(trial, f) > width:
                self.text(x, y, line, f, fill)
                y += leading
                line = word
            else:
                line = trial
        self.text(x, y, line, f, fill)
        return y

    def save(self, path):
        self.im.resize((W * SCALE, H * SCALE), Image.LANCZOS).save(path, optimize=True)


def median_rows():
    with open(BENCH) as fh:
        rows = json.load(fh)["workloads"]
    out = []
    for size in ("3x3", "5x5", "7x7"):
        (w,) = [r for r in rows if r["workload"] == f"median_filter 4096x4096 {size}" and r["dtype"] == "float32"]
        assert w["fast"]["engine"] == "gpu" and w["fast"]["bit_identical"]
        out.append((size.replace("x", " × "), w["scipy_ms"], w["fast"]["ms"], w["fast"]["speedup"]))
    return out


def seconds(ms):  # round half up: 1605.0 ms reads 1.61 s, not the float artefact 1.60
    return f"{ms / 1000 + 1e-9:.2f} s"


def millis(ms):
    return f"{ms + 1e-9:.2f} ms"


def times(x):
    return f"{x:,.0f}×"


NEW = [
    "minimum_filter", "maximum_filter", "minimum_filter1d", "maximum_filter1d",
    "rank_filter", "median_filter", "percentile_filter", "grey_erosion",
    "grey_dilation", "grey_opening", "grey_closing", "morphological_gradient",
    "morphological_laplace", "white_tophat", "black_tophat",
]


def left_column(c):
    c.text(L, 100, "SciMetal 0.1.1", F("sans", 25, "Semibold"), ACCENT)
    c.text(L + c.width("SciMetal 0.1.1", F("sans", 25, "Semibold")) + 14, 100,
           "November 2026", F("sans", 25), MUTED)

    y = c.wrap(L, 172, "Median filters and morphology, now on the Apple Silicon GPU.",
               F("sans", 58, "Bold"), INK, SPLIT - L - 40, 66)

    y = c.wrap(L, y + 58, "15 more scipy.ndimage functions. Same SciPy API.",
               F("sans", 27), MUTED, SPLIT - L - 40, 38)

    # The additions, set like a changelog.
    f = F("mono", 18)
    top = y + 62
    col_w = 300
    per_col = 8
    step = 27
    for i, name in enumerate(NEW):
        x = L + (i // per_col) * col_w
        yy = top + (i % per_col) * step
        c.text(x, yy, "+", f, ACCENT)
        c.text(x + 21, yy, name, f, INK)
    return top + (per_col - 1) * step


def chart(c):
    x0 = SPLIT + 70            # start of the time axis (0 s)
    x1 = R                     # 10 s
    span_ms = 10_000.0
    px = lambda ms: x0 + (x1 - x0) * ms / span_ms

    c.text(x0, 100, "median_filter on a 4096 × 4096 float32 image", F("sans", 25, "Semibold"), INK)
    c.text(x0, 132, "Time per call, Apple M1 Ultra. SciPy 1.18.1 runs on one thread.", F("sans", 21), MUTED)

    # Legend
    ly = 174
    c.rect(x0, ly - 13, x0 + 14, ly + 1, GREY)
    c.text(x0 + 22, ly, "SciPy", F("sans", 20), MUTED)
    lx = x0 + 22 + c.width("SciPy", F("sans", 20)) + 30
    c.rect(lx, ly - 13, lx + 14, ly + 1, ACCENT)
    c.text(lx + 22, ly, "SciMetal, default fast mode on the GPU", F("sans", 20), MUTED)

    rows = median_rows()
    top, group, bar = 214, 116, 32
    axis_y = top + group * len(rows) + 6

    # Gridlines first, so bars sit on top.
    for s in range(0, 11, 2):
        x = px(s * 1000)
        c.vline(x, top - 8, axis_y, HAIR if s else MUTED, 1.0 if s else 1.5)
        label = "0" if s == 0 else f"{s} s"
        c.text(x, axis_y + 30, label, F("sans", 19), MUTED, anchor="ms", tnum=True)

    for i, (window, scipy_ms, fast_ms, speedup) in enumerate(rows):
        y = top + i * group
        c.text(x0 - 18, y + bar + 4, window, F("sans", 22, "Medium"), INK, anchor="rm")

        # SciPy bar, true length.
        c.rect(x0, y, px(scipy_ms), y + bar, GREY)
        lab = seconds(scipy_ms)
        f = F("sans", 21, "Medium")
        if c.width(lab, f) + 24 < px(scipy_ms) - x0:
            c.text(px(scipy_ms) - 12, y + bar - 10, lab, f, INK, anchor="rs", tnum=True)
        else:
            c.text(px(scipy_ms) + 10, y + bar - 10, lab, f, INK, tnum=True)

        # SciMetal bar. At this scale 3.8 ms is a quarter of a unit wide, so it is
        # drawn as a 3-unit sliver: the narrowest mark that still prints.
        y2 = y + bar + 8
        c.rect(x0, y2, x0 + max(3.0, px(fast_ms) - x0), y2 + bar, ACCENT)
        f1, f2 = F("sans", 21, "Medium"), F("sans", 25, "Bold")
        t, sp = millis(fast_ms), f"{times(speedup)} faster"
        tx = x0 + 14
        sx = tx + c.width(t, f1, True) + 16
        c.rect(tx - 6, y2 - 2, sx + c.width(sp, f2, True) + 8, y2 + bar + 2, BG)  # keep gridlines out of the label
        c.text(tx, y2 + bar - 9, t, f1, INK, tnum=True)
        c.text(sx, y2 + bar - 9, sp, f2, ACCENT, tnum=True)

    return axis_y + 30


def footer(c, y_rule):
    c.hline(L, R, y_rule, HAIR)

    facts = [
        ("Byte-identical", "The new filters on the GPU match SciPy bit for bit on float32, uint8 and uint16 images."),
        ("1,660 tests", "from SciPy’s own morphology suite pass through SciMetal in strict mode."),
        ("47 functions", "now run natively: 28 ndimage filters, 12 FFTs and 7 signal routines."),
    ]
    col = (R - L) / 3
    for i, (head, body) in enumerate(facts):
        x = L + i * col + (0 if i == 0 else 28)
        if i:
            c.vline(L + i * col, y_rule + 22, y_rule + 104, HAIR)
        c.text(x, y_rule + 44, head, F("sans", 24, "Semibold"), INK)
        c.wrap(x, y_rule + 73, body, F("sans", 19), MUTED, col - 56, 26)

    yb = H - 42
    cmd = "pip install -U scimetal"
    f = F("mono", 22, "Medium")
    w = c.width(cmd, f)
    c.rect(L, yb - 30, L + w + 36, yb + 12, TRACK)
    c.text(L + 18, yb, cmd, f, INK)
    c.text(L + w + 64, yb, "github.com/tabulai/SciMetal", F("sans", 22, "Medium"), INK)
    c.text(R, yb, "Median of warm calls. macOS 26.5.1, NumPy 2.5.5. Full results in the repo.",
           F("sans", 17), MUTED, anchor="rs")


def main():
    c = Canvas()
    bottom_left = left_column(c)
    bottom_chart = chart(c)
    footer(c, max(bottom_left, bottom_chart) + 54)
    c.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
