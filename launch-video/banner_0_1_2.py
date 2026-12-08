#!/usr/bin/env python3
"""Render the SciMetal 0.1.2 release banner (3200x1800 PNG, 16:9).

Same paper-and-ink system as the 0.1.1 banner (banner.py) and the launch video
(render.py). The chart reads the saved M1 Ultra measurements in
bench/results/m1-ultra/segmentation_signal_voigt.json, so every bar and label
on it comes from a real run.

Usage:
  python3 banner_0_1_2.py      # writes scimetal-0.1.2-banner.png
"""
import json
import os

from banner import HAIR, H, L, R, Canvas, F, millis, times
from render import ACCENT, GREY, INK, MUTED, TRACK, BG

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.join(HERE, "..", "bench", "results", "m1-ultra", "segmentation_signal_voigt.json")
OUT = os.path.join(HERE, "scimetal-0.1.2-banner.png")

SPLIT = 720           # left column ends, chart begins

# (function, input in the JSON, row label, row detail), in descending speedup.
ROWS = [
    ("ndimage.distance_transform_edt", "2048² random mask, 35% foreground",
     "Distance transform", "2048 × 2048 mask"),
    ("special.voigt_profile", "1,048,576 positions, fixed widths",
     "Voigt profile", "1,048,576 samples"),
    ("ndimage.label", "2048² random mask, 35% foreground",
     "Labeling", "2048 × 2048 mask"),
    ("signal.savgol_filter", "64 × 65,536 samples, 31-point cubic",
     "Savitzky–Golay", "64 × 65,536, 31-point"),
    ("signal.freqz_sos", "24 sections × 65,536 frequencies",
     "Frequency response", "24 sections, 65,536 freqs"),
]

ENGINE = {"gpu": "Metal", "cpu": "native CPU"}

NEW = [
    "ndimage.distance_transform_edt",
    "ndimage.label",
    "signal.savgol_filter",
    "signal.freqz_sos",
    "special.voigt_profile",
]


def bench_rows():
    with open(BENCH) as fh:
        data = json.load(fh)
    env = data["environment"]
    assert env["chip"] == "Apple M1 Ultra" and env["scipy"] == "1.18.1"
    out = []
    for fn, inp, label, detail in ROWS:
        (w,) = [r for r in data["workloads"] if r["function"] == fn and r["input"] == inp]
        out.append((label, f"{detail} · {ENGINE[w['engine']]}",
                    w["scipy_ms"], w["scimetal_ms"], w["speedup"]))
    return out, env


def left_column(c):
    head = "SciMetal 0.1.2"
    c.text(L, 100, head, F("sans", 25, "Semibold"), ACCENT)
    c.text(L + c.width(head, F("sans", 25, "Semibold")) + 14, 100,
           "December 2026", F("sans", 25), MUTED)

    y = c.wrap(L, 172, "Segmentation, signal filters and Voigt profiles, now on Apple Silicon.",
               F("sans", 54, "Bold"), INK, SPLIT - L - 24, 62)

    y = c.wrap(L, y + 58, "5 more SciPy functions. Same SciPy API.",
               F("sans", 27), MUTED, SPLIT - L - 24, 38)

    # The additions, set like a changelog.
    f = F("mono", 19)
    top, step = y + 66, 38
    for i, name in enumerate(NEW):
        yy = top + i * step
        c.text(L, yy, "+", f, ACCENT)
        c.text(L + 21, yy, name, f, INK)
    return top + (len(NEW) - 1) * step


def chart(c, rows):
    x0 = SPLIT + 256           # start of the time axis (0 ms)
    x1 = R
    span_ms = 275.0
    px = lambda ms: x0 + (x1 - x0) * ms / span_ms
    cx = SPLIT + 40            # chart's left edge, where the titles start

    c.text(cx, 100, "Time per call, SciMetal vs. SciPy 1.18.1", F("sans", 25, "Semibold"), INK)
    c.text(cx, 132, "Apple M1 Ultra. Median of five warm calls.", F("sans", 21), MUTED)

    # Legend
    ly = 174
    c.rect(cx, ly - 13, cx + 14, ly + 1, GREY)
    c.text(cx + 22, ly, "SciPy", F("sans", 20), MUTED)
    lx = cx + 22 + c.width("SciPy", F("sans", 20)) + 30
    c.rect(lx, ly - 13, lx + 14, ly + 1, ACCENT)
    c.text(lx + 22, ly, "SciMetal, default fast mode", F("sans", 20), MUTED)

    top, group, bar, gap = 212, 86, 26, 6
    axis_y = top + group * (len(rows) - 1) + 2 * bar + gap + 12

    # Gridlines first, so bars sit on top.
    for ms in range(0, 251, 50):
        x = px(ms)
        c.vline(x, top - 8, axis_y, HAIR if ms else MUTED, 1.0 if ms else 1.5)
        c.text(x, axis_y + 28, "0" if ms == 0 else f"{ms} ms", F("sans", 18), MUTED,
               anchor="ms", tnum=True)

    for i, (label, detail, scipy_ms, fast_ms, speedup) in enumerate(rows):
        y = top + i * group
        mid = y + bar + gap / 2
        c.text(x0 - 18, mid - 4, label, F("sans", 21, "Medium"), INK, anchor="rs")
        c.text(x0 - 18, mid + 20, detail, F("sans", 16), MUTED, anchor="rs")

        # SciPy bar, true length.
        c.rect(x0, y, px(scipy_ms), y + bar, GREY)
        lab = millis(scipy_ms)
        f = F("sans", 19, "Medium")
        if c.width(lab, f, True) + 28 < px(scipy_ms) - x0:
            c.text(px(scipy_ms) - 10, y + bar - 7, lab, f, INK, anchor="rs", tnum=True)
        else:
            lx = px(scipy_ms) + 10
            c.rect(lx - 4, y - 1, lx + c.width(lab, f, True) + 6, y + bar + 1, BG)  # keep gridlines out of the label
            c.text(lx, y + bar - 7, lab, f, INK, tnum=True)

        # SciMetal bar. Under 2 ms is a few units wide at this scale, so it is
        # drawn as at least a 3-unit sliver: the narrowest mark that still prints.
        y2 = y + bar + gap
        c.rect(x0, y2, x0 + max(3.0, px(fast_ms) - x0), y2 + bar, ACCENT)
        f1, f2 = F("sans", 19, "Medium"), F("sans", 23, "Bold")
        t, sp = millis(fast_ms), f"{times(speedup)} faster"
        tx = x0 + 14
        sx = tx + c.width(t, f1, True) + 14
        c.rect(tx - 6, y2 - 1, sx + c.width(sp, f2, True) + 8, y2 + bar + 1, BG)  # keep gridlines out of the label
        c.text(tx, y2 + bar - 7, t, f1, INK, tnum=True)
        c.text(sx, y2 + bar - 6, sp, f2, ACCENT, tnum=True)

    return axis_y + 28


def footer(c, y_rule, env):
    c.hline(L, R, y_rule, HAIR)

    facts = [
        ("Exact segmentation", "Distance transforms return exact float64 distances. Labels and counts match SciPy."),
        ("SciPy fallback", "Arguments SciMetal doesn’t cover, such as anisotropic spacing, go through SciPy."),
        ("52 functions", "now run natively, up from 47. Voigt is the first from scipy.special."),
    ]
    col = (R - L) / 3
    for i, (head, body) in enumerate(facts):
        x = L + i * col + (0 if i == 0 else 28)
        if i:
            c.vline(L + i * col, y_rule + 22, y_rule + 100, HAIR)
        c.text(x, y_rule + 44, head, F("sans", 24, "Semibold"), INK)
        c.wrap(x, y_rule + 73, body, F("sans", 19), MUTED, col - 56, 26)

    yb = H - 42
    cmd = "pip install -U scimetal"
    f = F("mono", 22, "Medium")
    w = c.width(cmd, f)
    c.rect(L, yb - 30, L + w + 36, yb + 12, TRACK)
    c.text(L + 18, yb, cmd, f, INK)
    c.text(L + w + 64, yb, "github.com/tabulai/SciMetal", F("sans", 22, "Medium"), INK)
    c.text(R, yb, f"macOS 15+, Python 3.11+. Benchmarked on macOS {env['macos']}, NumPy {env['numpy']}.",
           F("sans", 17), MUTED, anchor="rs")


def main():
    rows, env = bench_rows()
    c = Canvas()
    bottom_left = left_column(c)
    bottom_chart = chart(c, rows)
    footer(c, max(bottom_left, bottom_chart) + 46, env)
    c.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
