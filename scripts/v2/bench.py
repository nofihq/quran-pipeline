#!/usr/bin/env python3
"""Score the v2 aligner's word sequence and timing against word-level truth.

Truth comes from the synthetic word benchmark (QDC word segments, known by
construction) or from the reviewed baseline's card timeline. Acoustic
posteriors are cached per audio hash so penalty sweeps only rerun the search.

  .venv/bin/python scripts/v2/bench.py --bench incoming/evaluation/synthetic/words11 \
      [--set P_REPEAT=-8 --set P_SKIP=-2] [--only REGEX] [--json out.json]
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import align as A  # noqa: E402

CACHE = A.ROOT / "output/v2-cache"


def cached_posteriors(path: Path, view: str | None = None) -> tuple[np.ndarray, float, np.ndarray]:
    view = view or A.VIEW
    if "|" in view:
        parts = [cached_posteriors(path, v) for v in view.split("|")]
        probs = np.exp(np.array([p[0].astype(np.float64) for p in parts])).max(0)
        return np.log(probs / probs.sum(1, keepdims=True) + 1e-30), parts[0][1], parts[0][2]
    if "+" in view:
        parts = [cached_posteriors(path, v) for v in view.split("+")]
        lp = np.log(np.mean([np.exp(p[0].astype(np.float64)) for p in parts], axis=0) + 1e-30)
        return lp, parts[0][1], parts[0][2]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:20]
    file = CACHE / (f"{digest}.npz" if view == "full" else f"{digest}-{view}.npz")
    if file.exists():
        data = np.load(file)
        if "env" in data:
            return data["lp"], float(data["frame"]), data["env"]
    audio = A.decode(path)
    lp = A.posteriors_view(audio, view)
    frame = len(audio) / 16000 / lp.shape[0]
    env = A.envelope(audio)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(file, lp=lp.astype(np.float32), frame=frame, env=env.astype(np.float32))
    return lp, frame, env


def run(path: Path) -> dict:
    lp, frame, env = cached_posteriors(path)
    return A.align_logprobs(lp.astype(np.float64), frame, env, lambda: A.decode(path))


def ayah_occurrences(words: list[dict]) -> list[dict]:
    """Group a word timeline into ayah occurrences; a backward jump starts a new one."""
    out = []
    for w in words:
        prev = out[-1] if out else None
        if prev and prev["key"] == w["key"] and w["word"] > prev["lastWord"]:
            prev["end"], prev["lastWord"] = w["end"], w["word"]
        else:
            out.append({"key": w["key"], "word": None, "start": w["start"], "end": w["end"], "lastWord": w["word"]})
    return out


def card_tokens(cards: list[dict]) -> list[dict] | None:
    """Reviewed cards as corpus words; only a card's first word carries an onset."""
    corpus = A.assets()[2]
    tokens = []

    def letters(text):
        return re.sub(r"[^\u0621-\u064a]", "", A.norm(text))

    for card in cards:
        if card["key"] not in corpus:   # opening formulas: not part of the ayah timeline
            continue
        verse = [letters(w["arabic"]) for w in corpus[card["key"]]["words"]]
        chunk = [w for w in (letters(x) for x in card["arabic"].split()) if w]
        at = next((i for i in range(len(verse) - len(chunk) + 1) if verse[i:i + len(chunk)] == chunk), None)
        if at is None:
            return None
        for k in range(len(chunk)):
            tokens.append({"key": card["key"], "word": at + k, "start": card["start"],
                           "end": card["end"], "noOffset": k != len(chunk) - 1,
                           **({"onset": card["start"]} if k == 0 else {"noOnset": True})})
    return tokens


def truth_and_pred(clip: dict, words: list[dict]) -> tuple[list[dict], list[dict]]:
    words = [w for w in words if not A.is_formula(w["key"])]   # truth timelines hold ayah words only
    if "tokens" in clip:
        return clip["tokens"], words
    if "cards" in clip:
        return card_tokens(clip["cards"]) or [], words
    truth = [{"key": f"{t['surah']}:{t['ayah']}", "word": None, "start": t["speechStart"], "end": t["speechEnd"]}
             for t in clip["truth"]]
    return truth, ayah_occurrences(words)


def score(truth: list[dict], pred: list[dict]) -> dict:
    t_seq = [(x["key"], x["word"]) for x in truth]
    p_seq = [(x["key"], x["word"]) for x in pred]
    matcher = difflib.SequenceMatcher(a=t_seq, b=p_seq, autojunk=False)
    onset, offset, ops = [], [], []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for i, j in zip(range(i1, i2), range(j1, j2)):
                if not truth[i].get("noOnset"):
                    onset.append(pred[j]["start"] - truth[i].get("onset", truth[i]["start"]))
                if not truth[i].get("noOffset"):
                    offset.append(pred[j]["end"] - truth[i]["end"])
        else:
            ops.append({"op": tag, "truth": t_seq[i1:i2], "pred": p_seq[j1:j2]})
    t_count, p_count = {}, {}
    for k in t_seq:
        t_count[k] = t_count.get(k, 0) + 1
    for k in p_seq:
        p_count[k] = p_count.get(k, 0) + 1
    extra = sum(max(0, p_count[k] - t_count.get(k, 0)) for k in p_count)
    missing = sum(max(0, t_count[k] - p_count.get(k, 0)) for k in t_count)
    return {"exact": t_seq == p_seq, "extraWords": extra, "missingWords": missing,
            "falseRepeat": any(p_count[k] > t_count.get(k, 0) and t_count.get(k, 0) >= 1 for k in p_count),
            "missedRepeat": any(t_count[k] > p_count.get(k, 0) >= 1 for k in t_count),
            "onset": onset, "offset": offset, "ops": ops}


def timing_p90(score: dict) -> dict:
    """Absolute error in seconds over matched, labelled boundaries only."""
    return {k + "P90": round(float(np.percentile(np.abs(score[k]), 90)), 3) if score[k] else None
            for k in ("onset", "offset")}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", type=Path, required=True)
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--only")
    parser.add_argument("--json", type=Path)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--no-refine", action="store_true")
    parser.add_argument("--view", default=A.VIEW)
    args = parser.parse_args()
    for item in args.set:
        name, value = item.split("=")
        setattr(A, name, float(value))
    A.VIEW = args.view
    if args.no_refine:
        A.refine_onsets = lambda occs, env: None
    manifest = json.loads((args.bench / "manifest.json").read_text(encoding="utf-8"))
    clips = manifest["clips"] if isinstance(manifest, dict) else manifest
    rows, onsets = [], []
    started = time.time()
    for clip in clips:
        if args.only and not re.search(args.only, clip["id"]):
            continue
        # A word whose construction span holds no audible speech means the source
        # word segmentation was misaligned: report such clips apart, never as errors.
        suspect = any(t["end"] - t.get("onset", t["start"]) < 0.1 for t in clip.get("tokens", []))
        result = run(args.bench / clip["file"])
        truth, pred = truth_and_pred(clip, result["words"])
        if not truth:
            suspect = True
        s = score(truth, pred)
        if not suspect:
            onsets += s["onset"]
        rows.append({"id": clip["id"], "truthSuspect": suspect, **{k: v for k, v in s.items() if k not in ("onset", "offset")},
                     **timing_p90(s)})
        if not args.quiet:
            flag = "OK " if s["exact"] else "BAD"
            print(f"{flag} {clip['id']:<40} extra={s['extraWords']} missing={s['missingWords']} "
                  f"p90={rows[-1]['onsetP90']} {json.dumps(s['ops'], ensure_ascii=False)[:160]}")
    abs_on = np.abs(onsets)
    signed = np.array(onsets)
    rows_all, rows = rows, [r for r in rows if not r["truthSuspect"]]
    summary = {"truthSuspect": [r["id"] for r in rows_all if r["truthSuspect"]], "onsetMedianSigned": round(float(np.median(signed)), 3) if len(signed) else None,
               "late03": round(float((signed > 0.3).mean()), 3) if len(signed) else None,
               "early03": round(float((signed < -0.3).mean()), 3) if len(signed) else None,
               "clips": len(rows), "exact": sum(r["exact"] for r in rows),
               "falseRepeat": sum(r["falseRepeat"] for r in rows), "missedRepeat": sum(r["missedRepeat"] for r in rows),
               "extraWords": sum(r["extraWords"] for r in rows), "missingWords": sum(r["missingWords"] for r in rows),
               "onsetP50": round(float(np.percentile(abs_on, 50)), 3) if len(abs_on) else None,
               "onsetP90": round(float(np.percentile(abs_on, 90)), 3) if len(abs_on) else None,
               "settings": args.set, "view": args.view, "seconds": round(time.time() - started, 1)}
    print(json.dumps(summary))
    if args.json:
        args.json.write_text(json.dumps({"summary": summary, "rows": rows_all}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
