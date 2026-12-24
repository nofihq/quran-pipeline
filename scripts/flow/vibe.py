"""What a picture shows and its mood, with CLIP ViT-L/14 on the GPU.

Run with the engine's environment (it has torch and transformers):

    .venv/bin/python scripts/flow/vibe.py < paths.json > results.json

Input is a JSON list; each entry is a video or image path, or {"id": ..., "images":
[paths]} for frames prepared elsewhere (screen.clean_frames paints over text first).
For each it returns:
  embedding  unit 768-d CLIP image vector (mean of the frames): the picture's
             subject, setting and style, used to match pictures to each other
             and to a recitation's original visuals
  scenery    mean share of the frames' probability on scenery prompts
  steady     share of frames that are mostly scenery
  vibe       "bright" (dreamy, colourful, flowers, sunlit), "dark" (night, rain,
             waves, storm) or "game" (Minecraft, Ghost of Tsushima, open worlds)
  vibes      the three moods' shares
  top        the best-matching prompt, for the log

Scores describe the picture for matching. Only burned-in text rules it out.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

MODEL = "openai/clip-vit-large-patch14"
REVISION = "32bd64288804d66eefd0ccbe215aa642df71cc41"
FRAMES = 8

SCENERY = {
    "bright": [
        "a bright dreamy video of colourful flowers", "a soft pastel sky with pink clouds",
        "a sunlit meadow at golden hour", "cherry blossom trees in spring", "sunlight through green leaves",
        "a dreamy nostalgic memory video with warm light", "a calm turquoise sea on a sunny day",
        "a field of wildflowers", "a peaceful green valley with a river", "white swans on a lake",
    ],
    "dark": [
        "dark ocean waves crashing on a beach at night", "a rainy night street with city lights",
        "walking alone down a street at night", "raindrops on a window at night",
        "dark stormy clouds over the sea", "a foggy dark forest", "a gloomy beach under a grey sky",
        "a night sky full of stars", "an empty road at night", "snow falling at night",
    ],
    "game": [
        "a Minecraft landscape", "scenery from the video game Ghost of Tsushima",
        "an open world video game landscape", "scenery from the video game Red Dead Redemption 2",
        "a video game character walking through a field", "a video game screenshot of mountains at sunset",
    ],
}
UNRELATED = [
    "a person talking to the camera", "a selfie video of a person", "people dancing", "a close-up of a face",
    "food on a plate", "a product advertisement", "a screenshot of text", "a meme with text", "a cartoon character",
    "a group of people", "a car", "a sports match", "a phone screen recording", "a man speaking in a podcast studio",
    "a woman posing for the camera", "a shopping haul", "a pet dog or cat", "people praying in a mosque",
    "a person reciting into a microphone", "a news broadcast", "a gaming menu screen", "a black screen",
]


def _frames(path: Path) -> list:
    from PIL import Image
    if path.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
        return [Image.open(path).convert("RGB")]
    import subprocess
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                str(path)], capture_output=True, text=True, timeout=30).stdout.strip() or 0)
    out = []
    for i in range(FRAMES):
        t = dur * (i + 0.5) / FRAMES
        raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{t:.2f}", "-i", str(path), "-frames:v",
                              "1", "-vf", "scale=448:-2", "-f", "image2pipe", "-vcodec", "png", "-"],
                             capture_output=True, timeout=60).stdout
        if raw:
            import io
            out.append(Image.open(io.BytesIO(raw)).convert("RGB"))
    return out


def main() -> None:
    import torch
    from transformers import CLIPModel, CLIPProcessor
    if not torch.cuda.is_available():
        raise SystemExit("vibe.py: CUDA is not available (no silent CPU fallback)")
    dev = "cuda"
    model = CLIPModel.from_pretrained(MODEL, revision=REVISION, dtype=torch.float16).to(dev).eval()
    proc = CLIPProcessor.from_pretrained(MODEL, revision=REVISION, use_fast=False)
    labels = [(v, p) for v, ps in SCENERY.items() for p in ps] + [("unrelated", p) for p in UNRELATED]
    with torch.no_grad():
        t = proc(text=[p for _, p in labels], return_tensors="pt", padding=True).to(dev)
        text = model.get_text_features(**t)
        text = (text / text.norm(dim=-1, keepdim=True)).float()
    scale = model.logit_scale.exp().float()
    kinds = np.array([k for k, _ in labels])
    results = []
    for p in json.load(sys.stdin):
        try:
            if isinstance(p, dict):
                from PIL import Image
                p, images = p["id"], p["images"]
                imgs = [Image.open(i).convert("RGB") for i in images]
            else:
                imgs = _frames(Path(p))
        except Exception as e:  # noqa: BLE001 - reported per file
            results.append({"path": p, "error": str(e)})
            continue
        if not imgs:
            results.append({"path": p, "error": "no frames"})
            continue
        with torch.no_grad():
            px = proc(images=imgs, return_tensors="pt")["pixel_values"].to(dev, torch.float16)
            emb = model.get_image_features(pixel_values=px).float()
            emb = emb / emb.norm(dim=-1, keepdim=True)
            probs = (scale * emb @ text.T).softmax(dim=-1).cpu().numpy()
        scenery_per_frame = probs[:, kinds != "unrelated"].sum(axis=1)
        vibes = {v: float(probs[:, kinds == v].sum(axis=1).mean()) for v in SCENERY}
        total = sum(vibes.values()) or 1.0
        mean = emb.mean(dim=0)
        mean = (mean / mean.norm()).cpu().numpy()
        best = int(probs.mean(axis=0).argmax())
        results.append({
            "path": p, "frames": len(imgs), "provider": "cuda:fp16",
            "scenery": round(float(scenery_per_frame.mean()), 4),
            "steady": round(float((scenery_per_frame >= 0.5).mean()), 4),
            "vibe": max(vibes, key=vibes.get), "vibes": {k: round(v / total, 4) for k, v in vibes.items()},
            "top": labels[best][1], "embedding": [round(float(x), 5) for x in mean],
        })
    json.dump(results, sys.stdout)


if __name__ == "__main__":
    main()
