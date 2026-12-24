#!/usr/bin/env python3
"""Cache passed creator posts as training data: int16 audio and the engine's
canonical words with times. Only bundles whose job status is pass, and never a
file whose audio hash is listed in --exclude (evaluation sources).

  .venv/bin/python scripts/v2/train/creator_cache.py BUNDLE_DIR... [--exclude hashes.txt]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/v2"))
import align as A  # noqa: E402
import phones as PN  # noqa: E402
import present as P  # noqa: E402
from data import CREATOR_CACHE  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bundles", nargs="+", type=Path)
    ap.add_argument("--exclude", type=Path)
    args = ap.parse_args()
    banned = set(args.exclude.read_text().split()) if args.exclude else set()
    CREATOR_CACHE.mkdir(parents=True, exist_ok=True)
    n = 0
    for d in args.bundles:
        job = json.loads((d / "job.json").read_text())
        if job["status"] != "pass" or job["sha256"] in banned:
            continue
        words = [[*map(int, w["key"].split(":")), w["word"], w["start"], w["end"]]
                 for w in json.loads((d / "alignment.json").read_text())["words"] if not P.is_formula(w["key"])]
        if len(words) < 3:
            continue
        # labels index the phone table by display word; skip the 4 ayahs where a display
        # word spans two model words (2:181, 8:6, 13:37, 37:130) rather than mislabel them
        if any(PN.corpus_map(f"{s}:{a}") != tuple((i,) for i in range(len(PN.corpus_map(f"{s}:{a}"))))
               for s, a, *_ in words):
            continue
        audio = A.decode(Path(job["input"]))
        name = job["sha256"][:16]
        np.save(CREATOR_CACHE / f"{name}.npy", (np.clip(audio, -1, 1) * 32767).astype(np.int16))
        (CREATOR_CACHE / f"{name}.json").write_text(json.dumps({"name": name, "input": job["input"], "words": words}))
        n += 1
    print("cached", n)


if __name__ == "__main__":
    main()
