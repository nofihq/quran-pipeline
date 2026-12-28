"""What is on screen: burned-in text, from sampled frames.

The decision this serves is "can this picture be reused as a clean background?".
Text laid over the picture (subtitles, a handle, a logo) makes the answer no, whatever it
says; a street sign or a lit shop front in the scene does not.

Frames are sampled evenly (two per second, at most MAX_FRAMES), scaled to
FRAME_WIDTH, and searched with RapidOCR's PP-OCR text detector, on the CPU (provider
recorded in `PROVIDER`): it is small and leaves the GPU to the subtitle engine. The
detector is language-blind and errs toward finding text. For a recitation post's own
picture that is the answer. In a background account's clip it also finds shop signs,
number plates, game bars, branches and lit windows, so there a second model looks at the
picture around each find and says whether the letters lie on top of the video or belong
to the scene (`captions.py`). Nothing else rules a picture out: people, crowds, mosques
and animals are all fine as backgrounds (the user's rule, 2026-12-20).
"""
from __future__ import annotations

import json
import math
import subprocess
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

import captions

ROOT = Path(__file__).resolve().parents[2]
FRAME_WIDTH = 540
MAX_FRAMES = 300        # two a second in the longest post taken: text that is up for one second is in two frames
PROVIDER = "cpu (onnxruntime 4 threads)"

# A text box counts when it is at least this tall (fraction of frame height) and this
# confident; the clip "has text" when such boxes appear in at least TEXT_FRAME_SHARE of
# the sampled frames or in TEXT_MIN_FRAMES frames, whichever is fewer.
TEXT_MIN_HEIGHT = 0.012
TEXT_MAX_HEIGHT = 0.12
# Large display calligraphy with a glow, and one-word captions with their diacritics
# (2026-12-20: 31 of 35 "clean" own pictures had such text), give boxes up to a third of
# the frame tall and barely wider than tall. Such a box counts when it is confident;
# texture comes out as boxes nearly the frame's height.
TEXT_MAX_HEIGHT_LARGE = 0.35
TEXT_MIN_SCORE_LARGE = 0.6
TEXT_MIN_SCORE = 0.5
TEXT_FRAME_SHARE = 0.15
TEXT_MIN_FRAMES = 2


BOXES_PER_FRAME = 16            # looked at by captions.py, the most central first


@dataclass
class Screen:
    frames: int
    text_frames: int
    text_boxes: list = field(default_factory=list)     # (frame_index, x0, y0, x1, y1) normalised
    duration: float = 0.0
    width: int = 0
    height: int = 0
    stopped_early: bool = False
    caption: float | None = None    # how surely the found text lies on top of the video; None: not looked at

    @property
    def has_text(self) -> bool:
        if self.caption is not None:
            return self.caption >= captions.SURE
        return self.text_frames >= max(1, min(TEXT_MIN_FRAMES, round(self.frames * TEXT_FRAME_SHARE)))

    def summary(self) -> dict:
        return {"frames": self.frames, "textFrames": self.text_frames,
                "hasText": self.has_text, "caption": self.caption, "duration": round(self.duration, 3),
                "width": self.width, "height": self.height}


def probe(path: Path) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                          "stream=codec_type,width,height,duration:format=duration", "-of", "json", str(path)],
                         check=True, capture_output=True, text=True, timeout=120).stdout
    return json.loads(out)


def frames(path: Path, count: int | None = None) -> tuple[list[np.ndarray], dict]:
    info = probe(path)
    video = [s for s in info["streams"] if s["codec_type"] == "video"]
    if not video:
        return [], info
    duration = float(info["format"].get("duration") or video[0].get("duration") or 0)
    n = count or max(1, min(MAX_FRAMES, math.ceil(2 * duration)))
    w, h = int(video[0]["width"]), int(video[0]["height"])
    # The shorter side is scaled to FRAME_WIDTH: a landscape frame scaled to 540 px wide
    # left one-word captions too small to be found.
    if w <= h:
        W, H = FRAME_WIDTH, round(FRAME_WIDTH * h / w / 2) * 2
    else:
        W, H = round(FRAME_WIDTH * w / h / 2) * 2, FRAME_WIDTH
    fps = n / max(duration, 0.1)
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-vf",
                          f"fps={fps:.6f},scale={W}:{H}", "-frames:v", str(n),
                          "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], check=True, capture_output=True,
                         timeout=600).stdout
    size = W * H * 3
    return [np.frombuffer(raw[i:i + size], np.uint8).reshape(H, W, 3)
            for i in range(0, len(raw) - size + 1, size)], info


@lru_cache(maxsize=1)
def _ocr():
    from rapidocr import RapidOCR
    # CPU on purpose: the detector is small (10 MB) and leaves the GPU to the subtitle
    # engine. A frame is about 1 s of processor work: 0.27 s with 4 threads, 0.17 s with 8
    # but a fifth more work.
    return RapidOCR(params={"Global.log_level": "error", "EngineConfig.onnxruntime.intra_op_num_threads": 4,
                            "EngineConfig.onnxruntime.inter_op_num_threads": 1})


def caption_on(frame: np.ndarray) -> bool:
    """A single picture (a post's cover) with text on top. It only saves a download, so it must be very sure."""
    return captions.lettering({0: frame}, {0: text_boxes(frame, strict=True)}, 1) >= captions.SURE_COVER


def text_boxes(frame: np.ndarray, strict: bool = False) -> list[tuple[float, float, float, float]]:
    """Text-line boxes (x0, y0, x1, y1, normalised). `strict` also keeps boxes a one-word
    caption gives (an Arabic word with its diacritics can be taller than wide)."""
    out = _ocr()(frame, use_det=True, use_cls=False, use_rec=False)
    boxes = getattr(out, "boxes", None)
    scores = getattr(out, "scores", None)
    if boxes is None:
        return []
    h, w = frame.shape[:2]
    keep = []
    for i, b in enumerate(np.asarray(boxes)):
        score = float(scores[i]) if scores is not None and i < len(scores) else 1.0
        x0, y0 = b[:, 0].min() / w, b[:, 1].min() / h
        x1, y1 = b[:, 0].max() / w, b[:, 1].max() / h
        bh, bw = (y1 - y0) * h, (x1 - x0) * w
        # A line of text is thin and at least as wide as tall; a tall blob is texture or a gradient.
        tall = y1 - y0
        if strict:
            line = bw >= 0.7 * bh and tall <= TEXT_MAX_HEIGHT_LARGE
        else:
            line = bw >= bh and (tall <= TEXT_MAX_HEIGHT or tall <= TEXT_MAX_HEIGHT_LARGE and score >= TEXT_MIN_SCORE_LARGE)
        if score >= TEXT_MIN_SCORE and tall >= TEXT_MIN_HEIGHT and line:
            keep.append((round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4)))
    return keep




def look(path: Path, strict: bool = False) -> Screen:
    """`strict` is for a recitation post's own picture: its creator almost always adds
    subtitles, and a false alarm costs nothing (library backgrounds stand in), so any box
    in TEXT_MIN_FRAMES frames counts. In clips from background accounts captions.py tells
    text on top of the video from text in the scene."""
    imgs, info = frames(path)
    video = [s for s in info["streams"] if s["codec_type"] == "video"]
    s = Screen(frames=len(imgs), text_frames=0,
               duration=float(info["format"].get("duration") or 0),
               width=int(video[0]["width"]) if video else 0, height=int(video[0]["height"]) if video else 0)
    found = {}
    order = list(range(0, len(imgs), 3)) + [i for i in range(len(imgs)) if i % 3]   # spread out first
    for i in order:
        boxes = text_boxes(imgs[i], strict=True)
        if boxes:
            found[i] = boxes
            s.text_frames += 1
            s.text_boxes.extend((i, *b) for b in boxes)
        # Use the whole sample as denominator. Stop only once even a clean
        # remainder cannot change the decision.
        if strict and s.has_text:
            s.stopped_early = i != order[-1]
            break
    if not strict:
        s.caption = captions.lettering(dict(enumerate(imgs)), found, min(TEXT_MIN_FRAMES, len(imgs)))
    return s


if __name__ == "__main__":
    import sys
    for p in sys.argv[1:]:
        print(p, json.dumps(look(Path(p)).summary()))


def paint_out_text(frame: np.ndarray) -> np.ndarray:
    """The frame with every detected text region painted over (OpenCV inpainting)."""
    import cv2
    res = _ocr()(frame, use_det=True, use_cls=False, use_rec=False)
    boxes = getattr(res, "boxes", None)
    if boxes is None or not len(boxes):
        return frame
    mask = np.zeros(frame.shape[:2], np.uint8)
    for b in np.asarray(boxes):
        cv2.fillPoly(mask, [b.astype(np.int32)], 255)
    mask = cv2.dilate(mask, np.ones((9, 9), np.uint8))
    return cv2.inpaint(frame, mask, 7, cv2.INPAINT_TELEA)


def clean_frames(path: Path, out_dir: Path, count: int = 8) -> list[Path]:
    """`count` text-free frames (PNG in out_dir), to read what the picture behind subtitles looks like."""
    import cv2
    imgs, _ = frames(path, count)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for i, frame in enumerate(imgs):
        dst = out_dir / f"{i:02d}.png"
        cv2.imwrite(str(dst), paint_out_text(frame))
        written.append(dst)
    return written
