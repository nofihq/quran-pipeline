#!/usr/bin/env python3
"""Rendered line-fit check for generated subtitles (independent of the
engine's own font-metric estimates).

The ASS is rendered by libass (ffmpeg `ass` filter and font directory, as in production) over a
black canvas of the style's resolution. At each card's midpoint the ink is measured and the card
fails if text is invisible, leaves the configured glyph-safe box, renders more
than the allowed English lines, or Arabic and English ink bands collide.

  .venv/bin/python evaluation/render_fit_check.py subtitles.ass [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# Same style selection as the v2 engine (scripts/v2/present.py).
STYLE_PATH = Path(os.environ.get("QP_SUBTITLE_STYLE", ROOT / "config/subtitle_style_v2.json"))
STYLE = json.loads(STYLE_PATH.read_text())
W, H = STYLE["resolution"]["width"], STYLE["resolution"]["height"]
BOUNDS = STYLE["layout"]["glyph_bounds"]
TOLERANCE = 6  # px: antialiasing/outline spill


def ass_time(value: str) -> float:
    h, m, s = value.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def dialogue(ass: str) -> list[dict]:
    rows = []
    for line in ass.splitlines():
        if line.startswith("Dialogue:"):
            parts = line.split(",", 9)
            rows.append({"start": ass_time(parts[1]), "end": ass_time(parts[2]), "style": parts[3],
                         "text": re.sub(r"\{[^}]*\}", "", parts[9])})
    return rows


def render_frame(ass_path: Path, t: float, workdir: Path) -> np.ndarray:
    fonts = ROOT / "assets/fonts/ttf"  # the directory production rendering uses
    sub = str(ass_path).replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
    raw = subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"color=c=black:s={W}x{H}:r=25:d={t + 0.2:.3f}",
                          "-vf", f"ass='{sub}':fontsdir='{fonts}'", "-ss", f"{t:.3f}", "-frames:v", "1",
                          "-f", "rawvideo", "-pix_fmt", "gray", "-"], check=True, capture_output=True, cwd=workdir).stdout
    return np.frombuffer(raw, np.uint8).reshape(H, W)


def bands(rows: np.ndarray) -> list[tuple[int, int]]:
    out, start = [], None
    for y, on in enumerate(rows):
        if on and start is None:
            start = y
        if not on and start is not None:
            out.append((start, y))
            start = None
    if start is not None:
        out.append((start, len(rows)))
    merged = []
    for b in out:  # join diacritic/stroke gaps inside one text line
        if merged and b[0] - merged[-1][1] <= 6:
            merged[-1] = (merged[-1][0], b[1])
        else:
            merged.append(b)
    return [b for b in merged if b[1] - b[0] >= 8]


def layer(ass: str, arabic: bool) -> str:
    keep = []
    for line in ass.splitlines():
        if line.startswith("Dialogue:"):
            is_arabic = bool(re.search(r"[\u0600-\u06ff\ufd3e\ufd3f\ue900-\uea1c]", line.split(",", 9)[9]))
            if is_arabic != arabic:
                continue
        keep.append(line)
    return "\n".join(keep) + "\n"


def measure(frame: np.ndarray) -> dict | None:
    ink = frame > 60
    ys, xs = np.nonzero(ink)
    if not len(xs):
        return None
    return {"left": int(xs.min()), "right": int(xs.max()), "top": int(ys.min()), "bottom": int(ys.max()),
            "lines": len(bands(ink.any(axis=1)))}


def check(ass_path: Path) -> dict:
    ass = ass_path.read_text()
    events = dialogue(ass)
    times = sorted({round((e["start"] + e["end"]) / 2, 3) for e in events if e["end"] - e["start"] > 0.1})
    results = []
    max_english = STYLE["layout"]["max_english_rendered_lines"]
    with tempfile.TemporaryDirectory() as tmp:
        layers = {}
        for name, is_arabic in (("arabic", True), ("english", False)):
            path = Path(tmp) / f"{name}.ass"
            path.write_text(layer(ass, is_arabic))
            layers[name] = path
        for t in times:
            ar = measure(render_frame(layers["arabic"], t, Path(tmp)))
            en = measure(render_frame(layers["english"], t, Path(tmp)))
            row = {"t": t, "arabic": ar, "english": en, "problems": []}
            active = [e for e in events if e["start"] <= t < e["end"]]
            if any(re.search(r"[\u0600-\u06ff]", e["text"]) for e in active) and not ar:
                row["problems"].append("Arabic card not visible")
            if any(not re.search(r"[\u0600-\u06ff]", e["text"]) and e["text"].strip() for e in active) and not en:
                row["problems"].append("English card not visible")
            for name, box in (("Arabic", ar), ("English", en)):
                if not box:
                    continue
                if box["left"] < BOUNDS["left"] - TOLERANCE or box["right"] > BOUNDS["right"] + TOLERANCE:
                    row["problems"].append(f"{name} outside horizontal safe area {box['left']}-{box['right']}")
                if box["top"] < BOUNDS["top"] - TOLERANCE or box["bottom"] > BOUNDS["bottom"] + TOLERANCE:
                    row["problems"].append(f"{name} outside vertical safe area {box['top']}-{box['bottom']}")
            if en and en["lines"] > max_english:
                row["problems"].append(f"English renders {en['lines']} lines (> {max_english})")
            if ar and ar["lines"] > 1:
                row["problems"].append(f"Arabic renders {ar['lines']} lines")
            if ar and en and en["top"] - ar["bottom"] < 4:
                row["problems"].append(f"Arabic and English collide (gap {en['top'] - ar['bottom']}px)")
            results.append(row)
    failing = [r for r in results if r["problems"]]
    return {"ass": str(ass_path), "cards": len(results), "failing": len(failing), "results": results}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("ass", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    report = check(args.ass)
    if args.json:
        args.json.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("ass", "cards", "failing")}))
    for r in report["results"]:
        if r["problems"]:
            print(r["t"], r["problems"])


if __name__ == "__main__":
    main()
