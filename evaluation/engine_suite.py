#!/usr/bin/env python3
"""Whole-engine verdicts on the labelled benchmarks (v2: aligner, phonetic
cross-check, retries, presentation and quality gates together).

For each clip the engine decides pass or hold; a pass is then scored against
the benchmark's word/ayah truth with scripts/v2/bench.py's scorer:

  pass-correct   passed and the spoken-word sequence matches the truth
  FALSE-PASS     passed with a wrong sequence (the failure that matters)
  hold-wrong     held, and the sequence was wrong (the gate did its job)
  hold-correct   held although the sequence was right (lost clip, safe)
  pass-policy    passed; differs from the label only by an owner-decided
                 convention (POLICY_ACCEPTED: partly heard words are shown)

Clips whose labels are known to be incomplete (independently verified, see
the December 2026 audit) are listed in LABEL_ERRORS and reported apart;
they are not silently counted as correct.

  .venv/bin/python evaluation/engine_suite.py [--bench reviewed26 ...] [--out DIR] [--json OUT]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/v2"))
import bench as B  # noqa: E402
import engine as E  # noqa: E402

BENCHES = ["reviewed26", "seed1", "words11", "words12"]
# Labels contradicted by independent evidence (phonetic model and/or MFCC-DTW of
# the two copies). Key: clip id -> what the label misses.
LABEL_ERRORS = {
    "reviewed-05": "label omits لَهُمْ after the first طُوبَىٰ (muaalem hears طوبى لهم twice)",
    "reviewed-06": "label omits ٱلْبَيْتِ before the restart of 22:26 (muaalem hears مكان البيت)",
    "syn004-noise-muhammad-57_25": "genuine repeat inside the source ayah recording (MFCC-DTW)",
    "syn012-noise-muhammad-3_199": "genuine repeat inside the source ayah recording (MFCC-DTW)",
    "syn016-clean-maher-72_21": "genuine repeat inside the source ayah recording (MFCC-DTW)",
    "syn021-reverb-ghamadi-46_28": "genuine repeat inside the source ayah recording (MFCC-DTW)",
    "syn037-reverb-ghamadi-71_5": "genuine repeat inside the source ayah recording (MFCC-DTW)",
    "syn031-phone-maher-30_19": "genuine repeat inside the source ayah recording: the free phoneme decoding "
                                "hears 30:21 words 2-7 twice (skeleton match 1.00 and 0.97)",
}


# Outputs that differ from the label only by a convention the owner decided
# (2026-12-12): a word the reciter starts but the clip cuts off (or a restart
# interrupts) is shown as a partial card. Key: clip id -> the accepted difference.
POLICY_ACCEPTED = {
    "reviewed-25": "shows 23:4 «وَٱلَّذِينَ», begun as the video cuts to the outro",
    "w000-words_clean-rifai-74_46": "shows 74:45 word 3, partly heard at the clip start",
    "w005-noisy_repeat-abdulbaset-83_18": "shows 83:19 «مَا», begun (مَ heard at 0.94) before the restart",
}


# An exception covers one insertion at one boundary, never the whole clip.
# None denotes an ayah occurrence in seed1, which has no word-level labels.
INSERTIONS = {
    "reviewed-05": (21, "13:29", 5),
    "reviewed-06": (31, "22:26", 4),
    "reviewed-25": (13, "23:4", 0),
    "syn004-noise-muhammad-57_25": (2, "57:26", None),
    "syn012-noise-muhammad-3_199": (1, "3:199", None),
    "syn016-clean-maher-72_21": (3, "72:23", None),
    "syn021-reverb-ghamadi-46_28": (3, "46:30", None),
    "syn031-phone-maher-30_19": (3, "30:21", None),
    "syn037-reverb-ghamadi-71_5": (3, "71:7", None),
    "w000-words_clean-rifai-74_46": (0, "74:45", 3),
    "w005-noisy_repeat-abdulbaset-83_18": (8, "83:19", 2),
}


def documented_difference(cid, truth, pred):
    if cid not in INSERTIONS:
        return False
    index, key, word = INSERTIONS[cid]
    expected = [(w["key"], w["word"]) for w in truth]
    expected.insert(index, (key, word))
    return expected == [(w["key"], w["word"]) for w in pred]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", nargs="*", default=BENCHES)
    ap.add_argument("--out", type=Path, default=ROOT / "output/engine-suite")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--view", default=E.DEFAULT_VIEW, help="phone or a letter-model comparison view")
    args = ap.parse_args()
    rows = []
    for bench in args.bench:
        base = ROOT / "incoming/evaluation/synthetic" / bench
        for clip in json.loads((base / "manifest.json").read_text())["clips"]:
            res = E.run(base / clip["file"], args.out / bench / clip["id"], args.view)
            truth, pred = B.truth_and_pred(clip, res["alignment"]["words"])
            score = B.score(truth, pred)
            exact = score["exact"]
            status = res["job"]["status"]
            verdict = ("pass-correct" if exact else "FALSE-PASS") if status == "pass" else \
                      ("hold-correct" if exact else "hold-wrong")
            known = documented_difference(clip["id"], truth, pred)
            if verdict == "FALSE-PASS" and known and clip["id"] in POLICY_ACCEPTED:
                verdict = "pass-policy"
            label = LABEL_ERRORS.get(clip["id"]) if known else None
            if not truth or res["job"].get("fault") or res["job"].get("sha256") != clip["sha256"]:
                verdict = "FAULT"
            # Use only matched boundaries. Reviewed cards give the first
            # onset and last end, and seed1 only has ayah intervals.
            rows.append({"bench": bench, "id": clip["id"], "verdict": verdict, "labelError": label,
                         "falseRepeat": score["falseRepeat"], "missedRepeat": score["missedRepeat"], **B.timing_p90(score),
                         "issues": res["quality"]["issues"],
                         "fault": res["job"].get("fault"),
                         "recoveredBy": res["alignment"].get("recoveredBy")})
            print(f"{bench:10s} {clip['id']:44s} {verdict:12s}{' (label error)' if label else ''} "
                  f"{rows[-1]['recoveredBy'] or ''} {'; '.join(res['quality']['issues'])[:110]}", flush=True)
    for bench in args.bench:
        c = Counter(r["verdict"] for r in rows if r["bench"] == bench and not r["labelError"])
        n_label = sum(1 for r in rows if r["bench"] == bench and r["labelError"])
        print(f"{bench}: {dict(c)}  (+{n_label} clips with known label errors, reported above)")
    if args.json:
        args.json.write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    if not rows or any(r["verdict"] == "FAULT" or r["verdict"] == "FALSE-PASS" and not r["labelError"]
                       for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
