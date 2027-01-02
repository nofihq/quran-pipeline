"""Fit the approved v2 ASS to the picture without changing words or cue times."""

import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import ImageFont

from video_edges import _stamp

FONTS = Path(__file__).resolve().parents[1] / "assets" / "fonts" / "ttf"
WIDTH = 1080
# For one small libass measurement frame per card, put each language in its own band.
BAND = 112
INSET = 12


def preset(style: dict, frame: tuple[int, int]) -> dict:
    return style.get("output_layouts", {}).get("portrait" if frame[1] > frame[0] else "landscape", {})


def _balance(text: str, font, limit: float) -> str:
    tags, sep, body = text.partition("}")
    if not sep:
        raise ValueError("expected a styled English cue")
    words = body.replace(r"\N", " ").split()
    widths = [font.getlength(w) for w in words]
    space = font.getlength(" ")
    total = sum(widths) + space * (len(words) - 1)
    if len(words) > 1 and total > limit:
        left, best = -space, float("inf")
        for i, width in enumerate(widths[:-1], 1):
            left += space + width
            longest = max(left, total - left - space)
            if longest < best:
                best, cut = longest, i
        return tags + sep + " ".join(words[:cut]) + r"\N" + " ".join(words[cut:])
    return tags + sep + " ".join(words)


def _scale(text: str, factor: float) -> str:
    # Include the ayah marker and the explicit return to the Arabic type size.
    return re.sub(r"\\fs([\d.]+)", lambda m: rf"\fs{float(m[1]) * factor:.3f}", text)


def _bounds(header: list[str], events: list[list[str]], work: Path) -> list:
    """Measure actual ink, including diacritics, in one batch without opening any footage."""
    lines = [f"PlayResY: {2 * BAND}" if l.startswith("PlayResY:") else l for l in header]
    n = len(events) // 2
    for i, event in enumerate(events):
        f = event.copy()
        f[1:3] = [_stamp(i // 2), _stamp(i // 2 + 1)]
        f[7] = str(INSET + (i % 2) * BAND)
        f[9] = re.sub(r"\\fade\([^)]+\)", "", f[9])
        lines.append(",".join(f))
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        (Path(tmp) / "fonts").symlink_to(FONTS, target_is_directory=True)
        (Path(tmp) / "probe.ass").write_text("\n".join(lines) + "\n", encoding="utf-8")
        raw = subprocess.check_output(
            ["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", f"color=black:s={WIDTH}x{2*BAND}:r=1:d={n}",
             "-vf", "ass=probe.ass:fontsdir=fonts,format=gray", "-frames:v", str(n), "-f", "rawvideo", "-"],
            cwd=tmp, timeout=60)
    result = []
    for band in np.frombuffer(raw, np.uint8).reshape(len(events), BAND, WIDTH):
        y, x = np.nonzero(band > 110)
        if not len(y) or y.min() == 0 or y.max() == BAND - 1 or x.min() == 0 or x.max() == WIDTH - 1:
            raise ValueError("missing or clipped subtitle while fitting output layout")
        result.append((int(y.min()) - INSET, int(y.max() - y.min()) + 1, int(x.max() - x.min()) + 1))
    return result


def apply(text: str, frame: tuple[int, int], style: dict, work: Path) -> str:
    layout = preset(style, frame)
    if not layout or "Style: Arabic," not in text:
        return text
    height = round(WIDTH * frame[1] / frame[0])
    limit = WIDTH - 2 * layout["margin"]
    font = ImageFont.truetype(str(FONTS / style["english"]["font_file"]), 256)
    lines = text.splitlines()
    events, indices, sizes = [], [], {}
    for i, line in enumerate(lines):
        if line.startswith("PlayResY:"):
            lines[i] = f"PlayResY: {height}"
        elif line.startswith(("Style: Arabic,", "Style: English,")):
            f = line.split(",")
            name = f[0].split()[1].lower()
            sizes[name] = float(f[2])
            f[1], f[2] = style[name]["font"], str(layout[name])
            f[-4] = f[-3] = str(layout["margin"])
            lines[i] = ",".join(f)
        elif line.startswith("Dialogue:"):
            f = line.split(",", 9)
            name = f[3].lower()
            if name == "arabic" and len(events) % 2 == 0:
                f[9] = _scale(f[9], layout[name] / sizes[name])
            elif name == "english" and len(events) % 2 and f[1:3] == events[-1][1:3]:
                f[9] = _balance(f[9], font, limit * sum(font.getmetrics()) / layout[name])
            else:
                raise ValueError("expected synchronized Arabic and English subtitle pairs")
            f[9] = f[9].replace(r"\q1", r"\q2")
            events.append(f)
            indices.append(i)
    if not events or len(events) % 2:
        raise ValueError("missing subtitle pair")
    header = lines[:indices[0]]
    bounds = _bounds(header, events, work)
    for f, (_, _, width) in zip(events, bounds):
        if width > limit:
            factor = (limit - 3) / width
            size = layout[f[3].lower()] * factor
            f[9] = rf"{{\fs{size:.3f}}}" + _scale(f[9], factor)
    if any(width > limit for _, _, width in bounds):
        bounds = _bounds(header, events, work)
        if any(width > limit for _, _, width in bounds):
            raise ValueError("subtitle exceeds output margins")
    for i in range(0, len(events), 2):
        (ay, ah, _), (ey, eh, _) = bounds[i:i+2]
        top = round(height * layout["center"] - (ah + layout["gap"] + eh) / 2)
        events[i][7] = str(top - ay)
        events[i + 1][7] = str(top + ah + layout["gap"] - ey)
    for i, f in zip(indices, events):
        lines[i] = ",".join(f)
    return "\n".join(lines) + "\n"
