"""Does lettering found in a picture lie on top of the video, or belong to the scene?

A caption, a handle or an app's logo makes a clip unusable as a background; a shop sign, a
number plate, a game's health bar or branches the text detector mistakes for letters do
not. The detector cannot tell them apart, so the square of picture around each find is
described by CLIP ViT-L/14 (the model vibe.py already uses, on the GPU, in the warm engine
process) and scored by a small linear judge, `config/caption_judge.json`.

The judge was trained on 22 December 2026 (evaluation/train_caption_judge.py, which also
prints its test on accounts and clips left out of training).
"""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

JUDGE = Path(__file__).resolve().parents[2] / "config" / "caption_judge.json"
SURE = 0.65                     # in the test, captioned clips reached 0.97 or more and clean ones 0.15 or less
SURE_COVER = 0.9
SIDE = 224                      # px, what CLIP sees


def square(frame: np.ndarray, box) -> np.ndarray:
    """The picture around one box: wide enough to show what the letters are on."""
    import cv2
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = box[0] * w, box[1] * h, box[2] * w, box[3] * h
    side = min(max(1.3 * (x1 - x0), 4 * (y1 - y0), 120), w, h)
    left = int(min(max(0, (x0 + x1) / 2 - side / 2), w - side))
    top = int(min(max(0, (y0 + y1) / 2 - side / 2), h - side))
    return cv2.resize(frame[top:top + int(side), left:left + int(side)], (SIDE, SIDE), interpolation=cv2.INTER_AREA)


def lettering(imgs: dict[int, np.ndarray], found: dict[int, list], need: int) -> float:
    """How surely (0-1) text lies on top of the picture in at least `need` of the frames."""
    import cv2

    import engine_call
    import screen
    if sum(bool(b) for b in found.values()) < need:
        return 0.0
    folder = Path(tempfile.mkdtemp(prefix="lettering-"))
    try:
        files, owner = [], []
        for i, boxes in found.items():
            for n, b in enumerate(sorted(boxes, key=lambda b: abs((b[0] + b[2]) / 2 - 0.5))[:screen.BOXES_PER_FRAME]):
                files.append(str(folder / f"{i}-{n}.png"))
                owner.append(i)
                cv2.imwrite(files[-1], square(imgs[i], b))
        scores = engine_call.describe(files)
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    best: dict[int, float] = {}
    for i, p in zip(owner, scores, strict=True):
        best[i] = max(best.get(i, 0.0), p)
    return round(sorted(best.values(), reverse=True)[need - 1], 4)


_model = None


def score(files: list[str]) -> list[float]:
    """Runs in the engine's environment (engine_worker.py)."""
    global _model
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    import vibe
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available (no silent CPU fallback)")
    if _model is None:
        judge = json.loads(JUDGE.read_text(encoding="utf-8"))
        _model = (CLIPModel.from_pretrained(vibe.MODEL, revision=vibe.REVISION, dtype=torch.float16).to("cuda").eval(),
                  CLIPProcessor.from_pretrained(vibe.MODEL, revision=vibe.REVISION, use_fast=False),
                  np.array(judge["weights"]), judge["bias"])
    model, proc, weights, bias = _model
    out: list[float] = []
    with torch.no_grad():
        for n in range(0, len(files), 64):
            imgs = [Image.open(f).convert("RGB") for f in files[n:n + 64]]
            px = proc(images=imgs, return_tensors="pt")["pixel_values"].to("cuda", torch.float16)
            e = model.get_image_features(pixel_values=px).float()
            e = (e / e.norm(dim=-1, keepdim=True)).cpu().numpy()
            out += (1 / (1 + np.exp(-(e @ weights + bias)))).tolist()
    return out
