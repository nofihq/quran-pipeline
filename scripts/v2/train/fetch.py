#!/usr/bin/env python3
"""Fetch training recitations: Quran.com (QDC) surah audio with per-word
segments for 11 reciters, restricted to surahs that no evaluation set uses.

Each surah is decoded once to 16 kHz mono int16 (`{rid}/{surah:03d}.npy`) and
its valid per-word spans are stored next to it (`{rid}/{surah:03d}.json`).
Surahs used by seed1, words11, words12 or reviewed26 are never fetched, so
fine-tuning cannot see the recordings or passages those sets score.

  .venv/bin/python scripts/v2/train/fetch.py [--max-mb 35]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "evaluation/synthetic"))
from build_word_benchmark import RECITERS, curl, get_json, verse_words  # noqa: E402

OUT = ROOT / "incoming/training/qdc"
EVAL = ROOT / "incoming/evaluation/synthetic"
CORPUS = ROOT / "models/quran-corpus/quran-uthmani-saheeh-international.json"
LIST = "https://api.qurancdn.com/api/qdc/audio/reciters/{rid}/audio_files"
SEGMENTS = "https://api.qurancdn.com/api/qdc/audio/reciters/{rid}/audio_files?chapter={surah}&segments=true"


def held_out_surahs() -> set[int]:
    held = set()
    for name in ("seed1", "words11", "words12", "reviewed26"):
        manifest = json.loads((EVAL / name / "manifest.json").read_text())
        for clip in manifest["clips"] if isinstance(manifest, dict) else manifest:
            held |= {t["surah"] for t in clip.get("truth", [])}
            held |= {int(t["key"].split(":")[0]) for t in clip.get("tokens", [])}
    return held


def decode16k(path: Path) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", "16000", "-f", "s16le", "-"],
                         check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.int16)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-mb", type=float, default=35.0)
    args = ap.parse_args()
    held = held_out_surahs()
    verses = {(v["surah"], v["ayah"]): v for v in json.loads(CORPUS.read_text())["verses"]}
    train = [s for s in range(1, 115) if s not in held]
    print(f"held out {len(held)} surahs; training candidates {train}", flush=True)
    total = 0.0
    for rid in RECITERS:
        listing = {f["chapter_id"]: f for f in get_json(LIST.format(rid=rid))["audio_files"]}
        folder = OUT / str(rid)
        folder.mkdir(parents=True, exist_ok=True)
        for surah in train:
            if surah not in listing or listing[surah]["file_size"] > args.max_mb * 1e6:
                continue
            npy, meta_path = folder / f"{surah:03d}.npy", folder / f"{surah:03d}.json"
            if npy.exists() and meta_path.exists():
                total += np.load(npy, mmap_mode="r").shape[0] / 16000
                continue
            meta = get_json(SEGMENTS.format(rid=rid, surah=surah))["audio_files"][0]
            spans = verse_words(meta, verses, surah)
            if not spans:
                continue
            mp3 = folder / f"{surah:03d}.mp3"
            mp3.write_bytes(curl(meta["audio_url"], 900))
            audio = decode16k(mp3)
            mp3.unlink()
            np.save(npy, audio)
            meta_path.write_text(json.dumps({"rid": rid, "surah": surah, "spans": {str(a): s for a, s in spans.items()},
                                             "ayahs": len([k for k in verses if k[0] == surah])}))
            total += len(audio) / 16000
            print(f"{RECITERS[rid]:<22} {surah:3d}  {len(audio) / 16000 / 60:6.1f} min  {len(spans)} ayahs with word spans"
                  f"  total {total / 3600:.1f} h", flush=True)
    print(f"done: {total / 3600:.1f} h", flush=True)


if __name__ == "__main__":
    main()
