#!/usr/bin/env python3
"""Independent witness for v2 jobs on clips that have no verified labels.

A different model family (Whisper large-v3, general multilingual ASR,
CTranslate2 float16, Systran/faster-whisper-large-v3 from the local Hugging
Face cache) transcribes the audio with word timestamps. It never sees the v2 result. Its transcript is then compared
with what the v2 job claims, on letter skeletons (no diacritics, unified
hamza/alef/ya/ta-marbuta), three ways:

  identity  the ayahs the witness text matches best, searched over the whole
            Quran, must overlap the job's verses
  content   precision: witness words found among the job's canonical words;
            recall: the job's distinct canonical words the witness also heard
            (Whisper collapses repeats, so repeat counts are not compared)
  timing    each witness word whose middle falls inside a card window should
            belong to that card's words (or a neighbour's, at the edges)

The witness is weaker than v2 (Whisper hallucinates, base size, coarse word
times), so it does not grade jobs. It only flags disagreements to inspect.
Generated subtitles are never ground truth; neither is this witness.

  .venv/bin/python evaluation/witness_check.py JOB_DIR [JOB_DIR ...] [--json OUT] [--device cuda]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/v2"))
import align as A  # noqa: E402
import present as P  # noqa: E402

WITNESS = "large-v3"   # alt: str(ROOT / "models/whisper-base-ar-quran/ct2-float16")
_NONLETTER = re.compile(r"[^ء-ي]")


def skel(text: str) -> str:
    return _NONLETTER.sub("", A.norm(text).replace("ٱ", "ا"))


@lru_cache(None)
def quran():
    corpus = json.loads(A.CORPUS.read_text())["verses"]
    words = {v["verseKey"]: [skel(w) for w in v["arabic"].split() if skel(w)] for v in corpus}
    index = defaultdict(set)
    for key, ws in words.items():
        for n in (2, 3):
            for i in range(len(ws) - n + 1):
                index[tuple(ws[i:i + n])].add(key)
    return words, index


def identify(tokens: list[str], top: int = 6) -> list[tuple[str, int]]:
    _, index = quran()
    hits = Counter()
    for n, weight in ((2, 1), (3, 2)):
        for i in range(len(tokens) - n + 1):
            keys = index.get(tuple(tokens[i:i + n]), ())
            if 0 < len(keys) <= 20:            # skip formulaic n-grams found everywhere
                for k in keys:
                    hits[k] += weight
    return hits.most_common(top)


@lru_cache(None)
def model(device: str):
    from faster_whisper import WhisperModel
    return WhisperModel(WITNESS, device=device, compute_type="float16" if device == "cuda" else "int8")


def transcribe(path: Path, device: str):
    segments, _ = model(device).transcribe(str(path), language="ar", beam_size=5, word_timestamps=True,
                                           vad_filter=False, condition_on_previous_text=False)
    return [(w.word, w.start, w.end) for s in segments for w in (s.words or [])]


def check(job_dir: Path, device: str) -> dict:
    job = json.loads((job_dir / "job.json").read_text())
    ali = json.loads((job_dir / "alignment.json").read_text())
    src = Path(job["input"])
    src = src if src.is_absolute() else ROOT / src
    heard = [(skel(w), s, e) for w, s, e in transcribe(src, device) if skel(w)]
    tokens = [w for w, _, _ in heard]
    words, _ = quran()
    words = {**words, **{k: [skel(w) for w in ar] for k, (ar, _) in P.FORMULAS.items()}}  # formulas say words too
    claimed = sorted(ali.get("words", []), key=lambda w: w["start"])
    verses = {c["verseKey"] for c in ali.get("cards", []) if not P.is_formula(c["verseKey"])} or set(ali.get("region") or [])
    ident = identify(tokens)
    top_keys = {k for k, _ in ident[:3]}
    claimed_words = {words[w["key"]][w["word"]] for w in claimed if w["word"] < len(words[w["key"]])}

    def found(w, pool):
        return w in pool or any(SequenceMatcher(None, w, x).ratio() >= 0.75 for x in pool)
    long_tokens = [t for t in tokens if len(t) >= 3]
    precision = sum(found(t, claimed_words) for t in long_tokens) / len(long_tokens) if long_tokens else 1.0
    long_claimed = [w for w in claimed_words if len(w) >= 3]
    recall = sum(found(w, set(tokens)) for w in long_claimed) / len(long_claimed) if long_claimed else 1.0

    # timing: witness words inside a card should be words of that card (or an edge neighbour)
    cards = ali.get("cards", [])
    card_words = []
    for c in cards:
        ws = words[c["verseKey"]][c["firstWord"]:c["lastWord"] + 1]
        card_words.append(set(ws))
    inside = agree = 0
    misplaced = []
    for w, s, e in heard:
        mid = (s + e) / 2
        for ci, c in enumerate(cards):
            if c["start"] <= mid < c["end"]:
                if len(w) < 3:
                    break                       # short particles match too easily to count
                inside += 1
                near = set().union(*card_words[max(0, ci - 1):ci + 2])
                own = any(SequenceMatcher(None, w, x).ratio() >= 0.75 for x in card_words[ci])
                edge = (mid - c["start"] < 0.6 or c["end"] - mid < 0.6) and any(
                    SequenceMatcher(None, w, x).ratio() >= 0.75 for x in near)
                exists = any(SequenceMatcher(None, w, x).ratio() >= 0.75 for x in set().union(*card_words))
                if own or edge:
                    agree += 1
                elif exists:
                    misplaced.append((round(mid, 2), w, ci))
                break
    flags = []
    if verses and tokens and not (verses & top_keys) and ident and ident[0][1] >= 6:
        flags.append(f"identity: witness best {ident[:3]} vs job {sorted(verses)}")
    if claimed_words and long_tokens and precision < 0.6:
        flags.append(f"witness heard words the job lacks (precision {precision:.2f})")
    if long_claimed and tokens and recall < 0.6:
        flags.append(f"job words the witness did not hear (recall {recall:.2f})")
    if misplaced:
        flags.append(f"{len(misplaced)} witness words heard in another card's window: {misplaced[:4]}")
    return {"job": str(job_dir), "status": job["status"], "verses": sorted(verses), "witnessTop": ident[:3],
            "precision": round(precision, 3), "recall": round(recall, 3), "timingAgree": f"{agree}/{inside}", "misplaced": misplaced,
            "witnessText": " ".join(tokens), "flags": flags}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs", nargs="+", type=Path)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    rows = []
    for j in args.jobs:
        r = check(j, args.device)
        rows.append(r)
        print(f"{j.name:40s} {r['status']:4s} P={r['precision']:.2f} R={r['recall']:.2f} timing={r['timingAgree']:7s} "
              f"{'FLAG ' + '; '.join(r['flags']) if r['flags'] else 'ok'}", flush=True)
    if args.json:
        args.json.write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    print(f"device={args.device} witness={WITNESS} jobs={len(rows)} "
          f"flagged={sum(bool(r['flags']) for r in rows)}")


if __name__ == "__main__":
    main()
