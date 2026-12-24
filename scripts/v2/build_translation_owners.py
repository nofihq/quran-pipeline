#!/usr/bin/env python3
"""Precompute English-token -> Arabic-word ownership for every verse.

English must be cut at the same places as the Arabic, so each fluent English
token needs an owning canonical Arabic word. This is text-only and identical
for every video, so it is computed once for the whole Quran with the project's
existing contextual aligner (scripts/align_translation_context.py, pinned
mBERT) and stored as a static table; the runtime engine only reads it.

Resumable: verses already in the table are skipped; `--first` lists verse keys
(or files of keys) to do before the rest.

  .venv/bin/python scripts/v2/build_translation_owners.py [--first KEYS...] [--batch 100]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BRIDGES = ROOT / "models/quran-corpus/quran-uthmani-bridges.json"
OUT = ROOT / "models/quranpipeline-aligner/translation-owners.json"
CONFIG = json.loads((ROOT / "config/translation_alignment.json").read_text(encoding="utf-8"))


def align(batch: list[dict], device: str = "cuda") -> dict:
    request = {"verses": [{
        "verseKey": v["verseKey"], "words": v["words"],
        "variants": [{"name": "bridges", "english": v["english"]},
                     {"name": "sahih", "english": v["partialEnglish"]},
                     {"name": "usmani", "english": v["alignedEnglish"]}],
    } for v in batch]}
    proc = subprocess.run([sys.executable, str(ROOT / "scripts/align_translation_context.py"),
                           "--model", str(ROOT / CONFIG["local_model_path"]), "--device", device,
                           "--layer", str(CONFIG["layer"])],
                          input=json.dumps(request), capture_output=True, text=True)
    if proc.returncode:
        raise RuntimeError(proc.stderr[-2000:])
    return json.loads(proc.stdout)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", nargs="*", default=[])
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--only", action="store_true", help="process only the --first keys")
    args = ap.parse_args()
    verses = {v["verseKey"]: v for v in json.loads(BRIDGES.read_text(encoding="utf-8"))["verses"]}
    table = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {"source": str(BRIDGES.relative_to(ROOT)), "verses": {}}
    first = []
    for item in args.first:
        first += Path(item).read_text(encoding="utf-8").split() if Path(item).exists() else [item]
    order = [k for k in dict.fromkeys(first + ([] if args.only else list(verses)))
             if k in verses and k not in table["verses"]]
    print(f"{len(table['verses'])} done, {len(order)} to do", flush=True)
    for i in range(0, len(order), args.batch):
        batch = [verses[k] for k in order[i:i + args.batch]]
        try:
            results = [align(batch, args.device)]
        except RuntimeError as err:  # isolate a failing verse instead of losing the batch
            print(f"batch failed ({str(err)[-300:]}); retrying verse by verse", flush=True)
            results = []
            for v in batch:
                try:
                    results.append(align([v], args.device))
                except RuntimeError as err1:
                    print(f"  {v['verseKey']} failed: {str(err1)[-200:]}", flush=True)
        for result in results:
            table["provenance"] = {**result["provenance"], "modelPath": CONFIG["local_model_path"]}
            for key, variants in result["verses"].items():
                table["verses"][key] = {name: {"tokens": v["tokens"], "owners": {str(t): o for t, o, _ in v["evidence"]}}
                                        for name, v in variants.items()}
        OUT.parent.mkdir(parents=True, exist_ok=True)
        tmp = OUT.with_suffix(".tmp")
        tmp.write_text(json.dumps(table, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        tmp.replace(OUT)
        print(f"{len(table['verses'])} / {len(verses)} verses", flush=True)


if __name__ == "__main__":
    main()
