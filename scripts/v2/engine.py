#!/usr/bin/env python3
"""Subtitle engine v2: phoneme alignment, independent checks and presentation.

  audio -> muaalem phoneme CTC (one forward pass, phonetic.py)
        -> passage search + repeat-aware Viterbi on canonical phonemes (align_phone.py, align.py)
        -> runs, layout-aware chunking, acoustic tails, English by ayah IDs (present.py)
        -> subtitles.ass, alignment.json, quality.json, metadata.json, job.json

The job passes only when every quality check passes; otherwise it is held with
the reasons recorded (fail closed). Nothing here is tied to a particular clip.

  .venv/bin/python scripts/v2/engine.py INPUT --out DIR [--view ft:wise-v1-50]
"""
from __future__ import annotations

import argparse
from functools import lru_cache
from itertools import accumulate, product, takewhile
import ctypes
import hashlib
import json
import multiprocessing
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from job_storage import exclusive  # noqa: E402
import agree  # noqa: E402
import align as A  # noqa: E402
import align_phone as AP  # noqa: E402
import echo  # noqa: E402
import ending  # noqa: E402
import phonetic as PH  # noqa: E402
import phones as PN  # noqa: E402
import rasm_witness as RW  # noqa: E402
import present as P  # noqa: E402
import foreign  # noqa: E402
import reentry  # noqa: E402
import repeat_reading  # noqa: E402
import tails as T  # noqa: E402
import turns  # noqa: E402

# Muaalem identifies the passage and times the canonical words. A second
# phoneme model and letter witnesses check uncertain words and repeats.
# Letter-only views are for comparison and cannot approve a job.
DEFAULT_VIEW = "phone"
MIN_WORD_CONFIDENCE = 0.05   # mean per-word posterior below this is not trusted
# Owner (15 December 2026): no human reviews holds, so a reciter's mistake (a stray
# into another verse, a false start, a skip ahead) never holds a Quran video. What
# cannot be verified is left untitled (a gap) and the rest is shown. Only a video
# with too little verified Quran is held. On by default since the battery showed no
# added leak (r50, r51); QP_GAPS=0 turns it off.
GAPS = os.environ.get("QP_GAPS", "1") != "0"
MIN_QURAN_RUN = 4   # consecutive verified canonical words a gapped video must keep
# The line the owner drew (15 December 2026): a blank is for the RECITER's mistake
# only. Speech the engine cannot place becomes a blank only when, decoded on its own,
# it is positively other Quran text than the passage expects there (a stray into
# another verse or surah, a false start ahead). Unplaced speech it cannot identify,
# or that is the expected text itself (mumbled, echoed, a missed repeat), is the
# ENGINE's weakness: it holds, and the engine must get better.
STRAY_PAD = 0.2      # s of context around an unplaced stretch, decoded on its own
STRAY_MIN_RUN = 3    # consecutive canonical words the stretch must read
# Positive evidence that the reciter left canonical words out (AP.absence_margin,
# nats): words said, 2,838 interior words of 80 passing clips, reach at most 4.45;
# the skipped «مِن» of 38:3 (two listeners heard it left out) scores 18.
ABSENCE_MIN = AP.ABSENCE_MIN
# A gapped video is a recitation with mistakes, not mistakes with some Quran: the
# untitled stretches may not outlast the verified words kept (review 15 Dec, Astra:
# a du'a ending in «حسبنا الله ونعم الوكيل» must not pass as 3:173).
MAX_GAP_SHARE = 0.5


RETRY_REPEAT_PENALTY = -4.0   # softer repeat jump, tried only when the cross-check heard unexplained speech


def _letter_run(audio, duration, env_db, view):
    """Comparison path: letter model plus the muaalem cross-check (two models)."""
    lp = A.posteriors_view(audio, view)
    frame = duration / lp.shape[0]
    result = A.align_logprobs(lp, frame, env_db, lambda: audio)
    phonetic = None
    if result["status"] == "aligned" and result["words"]:
        phonetic = PH.check(audio, result["words"], P.word_arabic)
        unheard = [f for f in phonetic["findings"] if f["kind"] == "heard-not-claimed"]
        if unheard:
            result, phonetic = _retry(audio, lp, frame, env_db, duration, view, result, phonetic, unheard)
    return result, phonetic, frame


def _retry(audio, lp, frame, env_db, duration, view, result, phonetic, unheard):
    """Speech the aligner did not explain is usually one copy of a repeat that it
    declined (the garbled second copy scored below the repeat penalty) or did
    not hear (full-context attention suppressed it). Try, in order: a softer
    repeat penalty; then the unexplained span and the same length before or
    after it decoded as separate windows, one copy each. A retry is accepted
    only when the independent phonetic cross-check then finds nothing."""
    def spans(side):
        out = []
        for f in unheard:
            a, b = max(0.0, f["start"] - 0.4), min(duration, f["end"] + 0.4)
            out += [(a, b), (max(0.0, a - (b - a)), a) if side < 0 else (b, min(duration, b + (b - a)))]
        return out
    attempts = [("repeat penalty %g" % RETRY_REPEAT_PENALTY, RETRY_REPEAT_PENALTY, []),
                ("local windows, copy before", A.P_REPEAT, spans(-1)),
                ("local windows, copy after", A.P_REPEAT, spans(1))]
    log = []
    for name, penalty, extra in attempts:
        # per call: no module-level state is changed (safe under concurrency)
        retry = A.align_logprobs(lp, frame, env_db, lambda: audio, extra_runs=extra, local_view=view,
                                 params={"P_REPEAT": penalty})
        if retry["status"] != "aligned" or not retry["words"]:
            continue
        second = PH.check(audio, retry["words"], P.word_arabic)
        log.append({"attempt": name, "findings": second["findings"]})
        if not second["findings"]:
            second["recoveredBy"] = name
            second["firstPass"] = phonetic["findings"]
            return retry, second
    phonetic["retries"] = log
    return result, phonetic


# Centred re-listening (review 15 Dec, Astra). The phoneme model hears the clip in
# 30 s windows, each frame from one window only; a phrase across a window edge is
# heard with half its context (7:50: «مِنَ الْمَاءِ» at 28.7-33.4 s, missed as a repeat).
# When the decoder leaves a repeat hidden or speech unplaced, the suspect stretch is
# heard again centred in windows of each length below, and only those frames are
# replaced. The new reading is taken only when both windows give the same words, every
# word outside the stretch keeps its identity and place, and the findings shrink.
RELISTEN_WINDOWS = (22.0, 16.0)   # the first (more context) is the reading kept; the second must agree
RELISTEN_PAD = 2.0          # s of the passage on each side of a suspect stretch
RELISTEN_KEEP = 0.3         # s an outside word may move


def _suspect(result) -> list[tuple[float, float]]:
    spans = _spans(result.get("unexplainedSpeech", [])) + \
        [tuple(sp) for sp in result.get("hiddenRepeatSpans") or []]
    return _merge([(max(0.0, a - RELISTEN_PAD), b + RELISTEN_PAD) for a, b in spans])


def _window(a, b, length, total, frame) -> tuple[float, float]:
    size = min(total, max(length, b - a + 4.0))
    s0 = min(max(0.0, (a + b - size) / 2), max(0.0, total - size))
    return round(s0 / frame) * frame, size              # the clip's own frame grid


def _relistened(audio, lp, frame, spans, length):
    """`lp` with each span's frames (and only those) re-heard centred in a
    `length`-second window."""
    out, sr, total = lp.copy(), 16000, len(audio) / 16000
    for a, b in spans:
        s0, size = _window(a, b, length, total, frame)
        piece, _ = PH.logprobs(audio[int(round(s0 * sr)):int(round((s0 + size) * sr))])
        lo = 0.0 if s0 <= 0 else 1.0                    # keep 1 s of context out, unless at the clip edge
        hi = size if s0 + size >= total - 1e-6 else size - 1.0
        base = int(round(s0 / frame))
        for k in range(max(int(a / frame), base + int(lo / frame)),
                       min(int(np.ceil(b / frame)), base + min(len(piece), int(hi / frame)), len(out))):
            out[k] = piece[k - base]
    return out


def _findings(r) -> int:
    return sum(len(r.get(k, [])) for k in ("hiddenRepeats", "unexplainedSpeech", "unprovenWords", "absentWords", "restartSubstitutions"))


def _same_speech(original, again, span):
    """The flagged sound belongs to the same fully heard words, in place.
    Compare every occurrence in order, including a repeat or a clipped edge."""
    if again.get("status") != "aligned" or any(again.get(k) for k in
            (*turns.BLOCK, "unprovenWords", "recitationSlips")):
        return False
    a, b = span
    xs, ys = turns._shown(original), turns._shown(again)
    if len(xs) != len(ys):
        return False
    local = []
    for x, y in zip(xs, ys):
        if (x["key"], x["modelWord"], x.get("cut")) != (y["key"], y["modelWord"], y.get("cut")):
            return False
        if max(abs(x[t] - y[t]) for t in ("start", "end")) > RELISTEN_KEEP:
            return False
        if x["start"] < b and x["end"] > a:
            if A.is_formula(x["key"]) or any(w.get("cut") or w["coverage"] != 1 or not foreign._solid(w)
                                             for w in (x, y)):
                return False
            if local and x["start"] - local[-1]["end"] > A.MAX_ONSET_LEAD:
                return False
            local.append(x)
    return len(local) >= 2 and local[0]["start"] <= a and local[-1]["end"] >= b


def _drawn_out(original, ref, span, streams, letters) -> bool:
    """The flagged sound is a vowel drawn out inside one word («دَآئِمُونَ», 70:23, 4 s): the second
    model reads the same words with that one whole, and both hear its consonants there once.
    The main model may hear more within the vowel (the ornaments of «وَٱلتَّرَآئِبِ», 86:7) when
    the letter model, too, writes just that word there."""
    a, b = span
    if ref.get("status") != "aligned" or any(ref.get(k) for k in (*turns.BLOCK, "unprovenWords", "recitationSlips")):
        return False
    xs, ys = turns._shown(original), turns._shown(ref)
    # the span is found with a sliding window: its edges are loose
    i = next((i for i, x in enumerate(xs) if x["start"] < a + 0.25 and b - 0.25 < x["end"]), None)
    k = i is not None and next((k for k, y in enumerate(ys) if y is turns._same(xs[i], ys)), None)
    if i is None or k is None:
        return False
    beside = lambda ws, n: [(w["key"], w["modelWord"]) for w in ws[max(0, n - 1):n + 2]]
    pair = xs[i], ys[k]
    if beside(xs, i) != beside(ys, k) or A.is_formula(pair[0]["key"]) \
            or max(abs(pair[0][t] - pair[1][t]) for t in ("start", "end")) > RELISTEN_KEEP \
            or any(w.get("cut") or w["coverage"] != 1 or not foreign._solid(w) for w in pair):
        return False
    row = PN.table()["ayahs"][pair[0]["key"]][pair[0]["modelWord"]]
    whole = {_consonants(PN._collapse(row[f])) for f in ("wasl", "start", "stop")}
    main, second = (_consonants([ch for t, ch, _ in reentry._events(*s) if w["start"] <= t < w["end"]]) for s, w in zip(streams, pair))
    if second not in whole or main in whole:
        return second in whole
    x = pair[0]
    written = [(h, s, e) for h, s, e in letters() if e > x["start"] + 0.1 and s < x["end"] - 0.1]
    within = lambda w, it: all(c in it for c in w)       # its letters in order, with strays between them
    return (any(w[:1] == main[:1] and w[-1:] == main[-1:] and len(w) < len(main) <= len(w) + 3 and within(w, iter(main))
                and not any(within(u + v, iter(main)) for u in whole for v in whole)      # said twice
                for w in whole)
            and len(written) == 1 and written[0][0] == _word_text(x["key"], x.get("word", x["modelWord"]))
            and written[0][1] < a + 0.5 and written[0][2] > b - 0.5)


def _relisten(audio, lp, frame, env_db, result):
    spans = _suspect(result)
    if not spans:
        return None
    # Two hearings agree only if they differ: a stretch so long (or a clip so short)
    # that both windows are the same audio gives one hearing (review 15 Dec, Astra).
    total = len(audio) / 16000
    if any(_window(a, b, RELISTEN_WINDOWS[0], total, frame) == _window(a, b, RELISTEN_WINDOWS[1], total, frame)
           for a, b in spans):
        return None
    tries = []
    for length in RELISTEN_WINDOWS:
        lp2 = _relistened(audio, lp, frame, spans, length)
        alt = AP.align_logprobs(lp2, frame, env_db)
        if alt.get("status") != "aligned" or alt.get("region") != result.get("region"):
            return None
        tries.append((alt, lp2))
    seqs = [[(w["key"], w["word"]) for w in alt["words"]] for alt, _ in tries]
    if seqs[0] != seqs[1]:
        return None
    if seqs[0] == [(w["key"], w["word"]) for w in result["words"]]:
        # Keep the original path and all its checks. Only an isolated alert
        # can be resolved this way, and an independent model must agree below.
        odd = _spans(result.get("unexplainedSpeech", []))
        if len(odd) == 1 and _findings(result) == 1 and all(_same_speech(result, r, odd[0]) for r, _ in tries):
            result["_confirmedSpan"] = odd[0]
        return None
    inside = lambda w: any(a <= (w["start"] + w["end"]) / 2 <= b for a, b in spans)
    for alt, _ in tries:
        if _findings(alt) >= _findings(result):
            return None
        rest = [w for w in alt["words"] if not inside(w)]
        kept = [w for w in result["words"] if not inside(w)]
        if len(rest) != len(kept) or any((x["key"], x["word"]) != (y["key"], y["word"])
                                         or abs(x["start"] - y["start"]) > RELISTEN_KEEP
                                         or abs(x["end"] - y["end"]) > RELISTEN_KEEP
                                         for x, y in zip(rest, kept)):
            return None
    alt, lp2 = tries[0]
    alt["relistened"] = [[round(a, 2), round(b, 2)] for a, b in spans]
    return alt, lp2


# The call to prayer shares entire phrases with the Quran. Require the
# independent letter model to identify a word outside its vocabulary.
ADHAN_WORDS = frozenset("الله اكبر اشهد ان لا اله الا محمدا رسول حي علي الصلاه الفلاح خير من النوم".split())


def _review_run(words, letters):
    """Continuous evidence for retaining a hold. Never used for approval."""
    prev = None
    best = length = 0
    corroborated = False
    for w in words:
        if A.is_formula(w["key"]) or w.get("cut") or w["coverage"] < .75 or not foreign._solid(w):
            prev = None
            continue
        if not prev or not _follows(prev, w):
            length, corroborated = 0, False
        length += 1
        if not corroborated:
            text = _word_text(w["key"], w["modelWord"])
            if text not in ADHAN_WORDS:
                # A conjunction or a clipped syllable can change the spelling
                # after transcoding. Keep the evidence local to this occurrence.
                corroborated = turns.exact(w, letters) or (len(text) >= 4 and
                    _heard_best(letters, w, set(), (w["start"], w["end"]))[0] >= WITNESS_MIN_SIMILARITY)
        if corroborated:
            best = max(best, length)
        prev = w
    return best


def _corroborated_edges(audio, main, alt, q, frame, ears):
    """Verify one missing edge word on either end of a stable passage.
    An independent letter model must read each whole word in its own
    ten-second window. A rate change checks the phone reading's stability,
    never counts as a separate witness."""
    window = 10 * 16000
    if (len(audio) < 2 * window or not alt.get("_path") or alt.get("status") != "aligned"
            or any(alt.get(k) for k in (*turns.BLOCK, "cutWordsNotShown", "recitationSlips", "unprovenWords"))
            or any(main.get(k) for k in ("hiddenRepeats", "ambiguousWith", "restartSubstitutions",
                                            "absentWords", "cutWordsNotShown"))):
        return None
    body, ws = main["_path"][2], alt["_path"][2]
    if not body or not ws or any(A.is_formula(w["key"]) for w in ws):
        return None
    # A weak, incomplete opening formula may have occupied the edge.
    if (A.is_formula(body[0]["key"]) and body[0]["key"] in main.get("incompleteFormulas", [])
            and body[0]["coverage"] < .5 and body[0]["end"] <= ws[0]["end"] + RETRY_KEEP_TOLERANCE):
        body = body[1:]
    if len(body) < TRUST_WORDS or not 1 <= len(ws) - len(body) <= 2:
        return None
    pairs = sorted(agree._pairs(ws, body))
    if len(pairs) != len(body):
        return None
    start = pairs[0][0]
    if start > 1 or len(ws) - start - len(body) > 1 or pairs != [(i + start, i) for i in range(len(body))]:
        return None
    missing = ([0] if start else []) + ([len(ws) - 1] if pairs[-1][0] < len(ws) - 1 else [])
    proof = []
    for i in missing:
        w = ws[i]
        a, b = (w, ws[1]) if not i else (ws[-2], w)
        if (not _follows(a, b) or w.get("cut") or not w["heardRequired"]
                or min(w["support"], w["coverage"]) < agree.OWN_CONSONANTS or w["pace"] < AP.MIN_PACE
                or not w["deletionMargin"] >= PHONE_WITNESS_MIN_MARGIN
                or len(AP.word_skeleton(*reentry._pos(w))) < 4
                or not ears.voiced(ws, i, i + 1, True)):
            return None
        t = len(audio) - window if i else 0
        local = dict(w, start=w["start"] - t / 16000, end=w["end"] - t / 16000)
        if not 0 <= local["start"] < local["end"] <= 10:
            return None
        still, record = RW.confirm(audio[t:t + window], [local], _uthmani_word)
        judged = record["judged"][0]
        if still or not judged["wholeWord"] or not judged["heard"]:
            return None
        lo, hi = judged["heard"]
        if lo < local["start"] - RW.FRAME or hi > local["end"] + RW.FRAME:
            return None
        proof.append(dict(judged, heard=[round(t / 16000 + v, 3) for v in (lo, hi)]))
    check, step = repeat_reading._view(audio, PHONE_WITNESS, 11, None, (q, frame))
    for i in missing:
        w = ws[i]
        heard = foreign._heard(check, step, w["start"] - step, w["end"] + step)
        if AP.skeleton_of(heard) != "".join(AP.word_skeleton(*reentry._pos(w))):
            return None
    verified = agree.assess(main, alt, q, frame, ears, TRUST_RUN, confirmed=set(missing))
    if verified:
        verified["witness"]["edgeLetters"] = dict(model=RW.MODEL_ID, device=RW.device(), words=proof)
    return verified


def _closing_words(audio, main, original, q, frame, env_db, ears):
    """The last words of the verse under another voice, when three speeds agree (agree.closing)."""
    from scipy.signal import resample_poly

    n = len(main["_path"][2])
    if not main.get("unexplainedSpeech") or not original.get("_path") or not 0 < len(original["_path"][2]) - n <= agree.CLOSING_WORDS:
        return None
    readings = [(original, q, frame)]
    for up, down in CLOSING_SPEEDS:
        lp, step = PH.logprobs(resample_poly(audio, up, down), PHONE_WITNESS)
        step *= down / up
        readings.append((AP.align_logprobs(lp, step, env_db), lp, step))
    more = agree.closing(main, readings)
    if not more:
        return None
    alt = agree.assess(main, original, q, frame, ears, TRUST_RUN, confirmed=set(range(n, n + more)))
    if alt:
        alt["recoveredBy"] = "verse ending under another voice, stable at three speeds"
    return alt


TAKBIR_WORDS = tuple(map(A.norm, ("الله", "أكبر", "كبر")))
CLOSING_SPEEDS = ((9, 10), (11, 10))


def _second_reading(audio, lp, result, env_db, source=None):
    """The second phoneme model's own alignment where the other models confirm it (agree)."""
    q, frame = PH.logprobs(audio, PHONE_WITNESS)
    heard, used = _letters(audio, {}), {}        # each heard word confirms one claim
    env = T.speech_envelope(audio)
    size = lambda w: max(1, len(AP.word_form(w["key"], w["modelWord"])))

    def letter(w):
        me = (w["key"], w["modelWord"], w["start"])
        best, pick = _heard_best(heard, w, {i for i, by in used.items() if by != me}, (w["start"], w["end"]))
        if best < WITNESS_MIN_SIMILARITY:
            # The context matcher can assign a whole word to the identical
            # suffix of its neighbour. Require a separate, timed emission
            # and independent free phonemes in the second reading.
            pick = _suffix_emission(w, heard, used, q, frame)
            if pick is None:
                return False
        if heard[pick][0] in TAKBIR_WORDS and heard[pick][0] != _word_text(w["key"], w["modelWord"]):
            return False            # «أكبر» of a takbir is no «كَبِيرٌ» of the verse
        used[pick] = me
        return True

    def restarts(w):
        begin = PH.skeleton(_word_text(w["key"], w["modelWord"]))[:2]
        return sum(len(begin) == 2 and w["start"] - 0.1 <= a < w["end"] and PH.skeleton(h).startswith(begin)
                   for h, a, _ in heard)

    def voiced(words, i, j, each):
        pace = float(np.median([(w["end"] - w["start"]) / size(w) for w in words if not A.is_formula(w["key"])]))
        if not each and _room(words[i - 1:j + 1], pace, env)[0] < TRUST_ROOM:
            return False
        return all(not A.is_formula(w["key"]) and (not each or w["end"] - w["start"] >= TRUST_ROOM * pace * size(w))
                   and _quiet(env, w["start"], min(w["end"], w["start"] + pace * size(w))) <= TRUST_QUIET
                   for w in words[i:j])

    def closing_takbir(last):
        tail = audio[round(last["start"] * 16000):]
        if len(audio) / 16000 - last["end"] <= AP.UNEXPLAINED_WINDOW:
            local, step = PH.logprobs(tail, PHONE_WITNESS)
            if foreign._takbir(foreign._heard(local, step, 0, len(tail) / 16000)):
                return len(audio) / 16000

    inv, free = AP._inverse(), [(t * frame, i) for t, i in AP.greedy(lp)]
    def unexplained(a, b):
        said = "".join(PH.skeleton(h) for h, s, e in heard if a <= (s + e) / 2 <= b)
        takbir = PH.skeleton("الله") + PH.skeleton("أكبر")
        if said and SequenceMatcher(None, said, takbir).ratio() >= WITNESS_MIN_SIMILARITY:
            return 0.0
        i, j = int(a / T.HOP), int(b / T.HOP) + 1
        near = env[max(0, i - 150):j + 150]
        return float((env[i:j] >= np.percentile(near, 90) - TRUST_QUIET_DB).sum() * T.HOP) if len(near) else 0.0

    ears = agree.Ears(letter, restarts, lambda a, b: "".join(inv[i] for t, i in free if a <= t < b),
                      voiced, _follows, unexplained, heard, lp, closing_takbir)
    if result.get("status") != "aligned" or not result.get("_path"):
        return None, q, frame
    original = AP.align_logprobs(q, frame, env_db)
    alt = agree.second_reading(result, q, frame, env_db, ears, TRUST_RUN, original=original)
    if alt is None:
        used.clear()
        retry = repeat_reading.retry(audio, result, original, env_db, ears._replace(main_frame=frame),
                                     PHONE_WITNESS, TRUST_RUN, RETRY_KEEP_TOLERANCE, _letter_centers,
                                     RELISTEN_WINDOWS[0], (q, frame))
        if retry:
            return retry
        used.clear()
        alt = _corroborated_edges(audio, result, original, q, frame, ears)
    if alt is None:
        used.clear()
        retry = ending.recover(audio, source, result, original, env_db, ears, TRUST_RUN, PHONE_WITNESS)
        if retry:
            return retry
    if alt is None:
        used.clear()
        alt = _closing_words(audio, result, original, q, frame, env_db, ears)
    if alt is None:
        # The second model can complete an ayah from memory. An unconfirmed
        # reading can justify keeping the source, never showing its words.
        alt = {"status": "no second reading", "words": []}
    if original.get("_path"):
        alt["_reviewRun"] = _review_run(turns._shown(original), heard)
    return alt, alt.pop("_mixed", q), frame


def _passage_span(result, lp, q, frame, env):
    """Bracket the unexplained speech at real pauses, never inside a CTC
    blank on a sustained vowel. No search over favourable cut points."""
    spans = _spans(result["unexplainedSpeech"])
    centers = sorted((a + b) / 2 for a, b in spans)
    left, right = 0, len(lp)
    active = np.flatnonzero((lp.argmax(1) != 0) | (q.argmax(1) != 0))
    for i, j in zip(active, active[1:]):
        if (j - i - 1) * frame < foreign.PAUSE or _quiet(env, (i + 1) * frame, j * frame) < TRUST_QUIET:
            continue
        cut = int((i + 1 + j) // 2)
        if cut * frame < centers[0]:
            left = cut
        if cut * frame > centers[-1]:
            right = cut
            break
    if left or right < len(lp):
        return left, right


def _passage_piece(m, q, frame, env, voice, letters, inserted):
    """Apply the ordinary ambiguity, audio and trust checks to each piece
    in isolation. Both decoders must place the same occurrences in time."""
    readings = []
    for stream in (m, q):
        r = AP.align_logprobs(stream, frame, env)
        if (not r.get("_path") or not r["words"] or any(r.get(k) for k in turns.BLOCK)
                or r["cutWordsNotShown"] or r["recitationSlips"] or _silent_words(r["words"], env)
                or any(w.get("cut") or not w["heardRequired"] or w["confidence"] < MIN_WORD_CONFIDENCE
                       for w in r["words"])):
            return None
        path = r["_path"][2]
        if (any(w.get("cut") or A.is_formula(w["key"]) for w in path)
                or len(set(map(reentry._pos, path))) < TRUST_WORDS
                or not all(reentry._strong(w) for w in (path[0], path[-1]))):
            return None
        # No stray onset in the pause or between two words. The global
        # phonetic diff alone can miss an extra short word.
        heard = [(round(t * frame, 3), AP._inverse()[i]) for t, i in AP.greedy(stream)]

        def placed(t):
            return any(w["start"] <= t < w["end"] for w in path)

        if (any(c in AP.CONSONANTS and not placed(t) for t, c in heard)
                or any(not placed((a + b) / 2) for _, a, b in letters)):
            return None
        if PH.compare(heard, len(stream) * frame, r["words"], P.word_arabic, spoken=True)["findings"]:
            return None
        if r["unprovenWords"]:
            if inserted or stream is q:
                return None
            trusted, _ = _trusted(r, path, voice)
            if any(w["pathIndex"] not in trusted for w in r["unprovenWords"]):
                return None
            r["trusted"] = list(trusted.values())
        readings.append(r)
    first, other = (r["_path"][2] for r in readings)
    if len(first) != len(other) or any(
            turns.match(w, other, RETRY_KEEP_TOLERANCE) is not y or abs(w["end"] - y["end"]) > RETRY_KEEP_TOLERANCE
            for w, y in zip(first, other)):
        return None
    if inserted:
        # One straight, unique passage. Every word needs its own exact
        # token and free phones. A repeated token cannot witness two words.
        if len(first) != len(letters) or not all(map(_follows, first, first[1:])):
            return None
        primary, events = reentry._events(m, frame), reentry._events(q, frame)
        for w, y, (h, a, b) in zip(first, other, letters):
            free = "".join(c for t, c, p in primary if w["start"] <= t < w["end"] and p >= AP.HEARD)
            got, own, said = agree._matched(w, PN._collapse(free))
            if (h != _word_text(*reentry._pos(w)) or a < max(w["start"], y["start"])
                    or b >= min(w["end"], y["end"]) or not foreign._solid(w)
                    or got != said or got < max(1, own - 1, agree.OWN_CONSONANTS * own)
                    or not turns.spoken(y, events)):
                return None
    else:
        # Keep the ordinary reading, including each repeat. The letter
        # tokenizer can split a word (or merge two) in the body.
        def corroborated(w):
            said = "".join(h for h, a, b in letters if w["start"] <= (a + b) / 2 < w["end"])
            context = [_word_text(w["key"], w["modelWord"] + d) for d in (-1, 0, 1)]
            return _own_letters(said, *context) >= WITNESS_MIN_SIMILARITY

        if (not corroborated(first[0]) or not corroborated(first[-1])
                or sum(map(corroborated, first)) < TRUST_HEARD * len(first)):
            return None
    return readings[0]


def _joined_passage(audio, result, lp, frame, env, witness, letter_centers):
    """One unrelated passage before, within or after the primary surah.
    Only the proven joins may cross backwards. A middle insert must
    return to the very next word, even across an ayah boundary."""
    q, step = witness()
    if q.shape != lp.shape or step != frame:
        return None
    bounds = _passage_span(result, lp, q, frame, env)
    if not bounds:
        return None
    a, b = bounds
    letters = letter_centers()
    body = result["region"][0].split(":")[0]
    # Cheap veto before any new searches. An exact written span outside
    # the primary surah must exist once in the entire Quran.
    text = [h for h, t, u in letters if a * frame <= (t + u) / 2 < b * frame]
    if len(text) < TRUST_WORDS:
        return None
    seq, texts, _, index, _, _ = AP._word_seq()
    starts = [p for p in index.get(text[0], ()) if texts[p:p + len(text)] == text]
    if len(starts) != 1:
        return None
    insert_surah = seq[starts[0]][0].split(":")[0]
    if insert_surah == body:
        return None
    voice = T.speech_envelope(audio)
    parts, region, joins, words, trusted = [], [], [], [], []
    for i, j in ((0, a), (a, b), (b, len(lp))):
        if i == j:
            continue
        offset, stop = i * frame, j * frame
        local = [(h, t - offset, u - offset) for h, t, u in letters if offset <= (t + u) / 2 < stop]
        inserted = i == a
        piece = _passage_piece(lp[i:j], q[i:j], frame,
                               env[round(offset / A.ENV_HOP):round(stop / A.ENV_HOP)],
                               voice[round(offset / T.HOP):round(stop / T.HOP)], local, inserted)
        if not piece or piece["region"][0].split(":")[0] != (insert_surah if inserted else body):
            return None
        parts.append(piece["_path"][2])
        region.extend(piece["region"])
        if words:
            joins.append(len(words))
        for dest, src in ((words, piece["words"]), (trusted, piece.get("trusted", []))):
            dest.extend(dict(w, start=round(w["start"] + offset, 3), end=round(w["end"] + offset, 3)) for w in src)
    if len(parts) == 3 and not _follows(parts[0][-1], parts[2][0]):
        return None
    if _detours(words):
        return None
    # The new reading may replace forced words inside the insert only.
    old = [w for w in result["words"] if w["end"] <= a * frame or w["start"] >= b * frame]
    kept = [w for w in words if w["key"].split(":")[0] == body]
    if len(old) != len(kept) or any(
            (x["key"], x["word"]) != (y["key"], y["word"])
            or abs(x["start"] - y["start"]) > RETRY_KEEP_TOLERANCE
            or abs(x["end"] - y["end"]) > RETRY_KEEP_TOLERANCE for x, y in zip(old, kept)):
        return None
    return dict(status="aligned", words=words, region=list(dict.fromkeys(region)), _joins=joins,
                recoveredBy="independently aligned passages", witness={"passageStarts": joins, "trusted": trusted})


def _isolated_stray(audio, result, lp, frame, env, second, letters):
    """A passage from another surah interrupts a line. The mistaken
    continuation can start like the correct one, creating false repeat
    alerts inside the detour and a real repeated word on the return."""
    spans = result.get("hiddenRepeatSpans") or []
    if (not spans or len(spans) != len(result.get("hiddenRepeats", []))
            or len(result.get("unexplainedSpeech", [])) != 1
            or any(result.get(k) for k in ("unprovenWords", "cutWordsNotShown", "recitationSlips",
                                             "absentWords", "compressedWords", "ambiguousWith",
                                             "incompleteFormulas", "restartSubstitutions"))):
        return None
    words = result["words"]
    if not any(x["key"] == y["key"] and x["word"] + 1 < y["word"] for x, y in zip(words, words[1:])):
        return None
    q = second()
    if q.shape != lp.shape:
        return None
    active = np.flatnonzero((lp.argmax(1) != 0) | (q.argmax(1) != 0))
    pauses = [(s + 1 + t) // 2 for s, t in zip(active, active[1:])
              if (t - s - 1) * frame >= .32 and _quiet(env, (s + 1) * frame, t * frame) >= TRUST_QUIET]
    # Require one unambiguous pause at either edge of the alert.
    left, right = [[int(i) for i in pauses if abs(i * frame - t) <= .6]
                   for t in _spans(result["unexplainedSpeech"])[0]]
    if len(left) != 1 or len(right) != 1 or left[0] >= right[0]:
        return None
    i, j = left[0], right[0]
    a, b = i * frame, j * frame
    before, after = [w for w in words if w["end"] <= a], [w for w in words if w["start"] >= b]
    if (min(len(before), len(after)) < TRUST_WORDS or not _follows(before[-1], after[0])
            or reentry._pos(after[0]) != reentry._pos(after[1])
            or any(w["start"] < t < w["end"] for t in (a, b) for w in words)
            or any(A.is_formula(w["key"]) for w in words)):
        return None

    def local(lo, hi, stream):
        window = env[round(lo * frame / A.ENV_HOP):round(hi * frame / A.ENV_HOP)]
        r = AP.align_logprobs(stream[lo:hi], frame, window)
        blocked = (*turns.BLOCK, "unprovenWords", "cutWordsNotShown", "recitationSlips")
        if r.get("status") == "aligned" and r.get("_path") and not any(r.get(k) for k in blocked):
            return r["_path"][2]
        return []

    # Two unconstrained searches must hear the same straight, distinct
    # passage with every word strong, plus independent timed letter tokens.
    insert, other = (local(i, j, stream) for stream in (lp, q))
    tokens = [(h, (t + u) / 2) for h, t, u in letters()]
    here = [(h, t - a) for h, t in tokens if a <= t < b]
    if (len(insert) < 2 * STRAY_MIN_RUN or len(other) != len(insert) or len(here) != len(insert)
            or any(w["key"].split(":")[0] == insert[0]["key"].split(":")[0] for w in words)
            or not all(map(_follows, insert, insert[1:]))
            or sum(h == _word_text(*reentry._pos(w)) for (h, _), w in zip(here, insert)) < TRUST_HEARD * len(insert)):
        return None
    for x, y, (h, t) in zip(insert, other, here):
        if (reentry._pos(x) != reentry._pos(y) or not all(map(reentry._strong, (x, y)))
                or not max(x["start"], y["start"]) <= t < min(x["end"], y["end"])
                or not reentry._one_edit(h, _word_text(*reentry._pos(x)))):
            return None

    # The original main reading must be stable on each side independently.
    for lo, hi, kept in ((0, i, before), (j, len(lp), after)):
        aligned = local(lo, hi, lp)
        if len(aligned) != len(kept) or any(
                reentry._pos(x) != reentry._pos(y) or x.get("cut") != y.get("cut")
                or max(abs(x[k] + lo * frame - y[k]) for k in ("start", "end")) > RETRY_KEEP_TOLERANCE
                for x, y in zip(aligned, kept)):
            return None
    if not _verified_return(audio, lp, frame, a, b, after, spans, tokens):
        return None
    clean = lp.copy()
    clean[i:j] = -1e4
    clean[i:j, 0] = 0
    start, end = (f"{w['key']}:{w['modelWord']}" for w in (insert[0], insert[-1]))
    reason = f"interrupted by a different passage ({start} to {end})"
    return dict(status="aligned", words=before + after, region=result["region"],
                recoveredBy="independent readings on both sides of a stray",
                _repairs=[(a, b, reason, None)]), clean


def _verified_return(audio, lp, frame, a, b, after, spans, tokens):
    """All repeat alerts must belong to the stray or to a proven restart.
    A separate decode from the pause avoids a model window seam."""
    first = after[0]
    run = [first]
    for w in after[1:]:
        if reentry._pos(w) != reentry._pos(first):
            break
        run.append(w)
    if (len(run) < 2 or len(run) == len(after) or not _follows(run[-1], after[len(run)])
            or any(not (a <= s < t <= b or any((s, t) == (w["start"], w["end"]) for w in run))
                   for s, t in spans)):
        return False
    q, step = PH.logprobs(audio[round(b * 16000):round((run[-1]["end"] + 6) * 16000)], PHONE_WITNESS)
    for w in run:
        s, t = w["start"], w["end"]
        target = "".join(AP.word_skeleton(*reentry._pos(w))).replace("ں", "ن")
        if (len(target) < 3 or w.get("cut") or w["coverage"] != 1 or w["support"] != 1
                or [h for h, u in tokens if s <= u < t] != [_word_text(*reentry._pos(w))]
                or any(AP.skeleton_of(h).replace("ں", "ن") != target for h in
                       (foreign._heard(lp, frame, s, t), foreign._heard(q, step, 0 if w is first else s - b, t - b)))):
            return False
    return True


def _phone_run(audio, duration, env_db, second_reading=False, source=None):
    """Check the forced path against free decoding and independent readings."""
    lp, frame = PH.logprobs(audio)
    result = AP.align_logprobs(lp, frame, env_db)
    witness = lru_cache(None)(lambda: PH.logprobs(audio, PHONE_WITNESS))
    letters = lru_cache(None)(lambda: _letter_centers(audio))
    if (not second_reading and TRUST and GAPS and PH.model_name() == "muaalem"
            and result.get("unexplainedSpeech") and not result.get("ambiguousWith")):
        result = _joined_passage(audio, result, lp, frame, env_db, witness, letters) or result
    if result["status"] == "aligned" and result["words"] and _head_unexplained(result):
        retried = _preview_retry(lp, frame, env_db, result) or _prayer_retry(lp, frame, env_db, result) \
            or _surah_end_retry(lp, frame, env_db, result, letters, witness)
        if retried is not None:
            result = retried
    if result["status"] == "aligned" and result["words"] and _suspect(result):
        again = _relisten(audio, lp, frame, env_db, result)
        if again is not None:
            result, lp = again
    if second_reading:
        result, lp, frame = _second_reading(audio, lp, result, env_db, source)
        if result is None:
            return {"status": "no second reading", "words": []}, None, frame
    elif GAPS and result.get("_path") and PH.model_name() == "muaalem":
        def second():
            return witness()[0]

        retry = reentry.preview(result, lp, frame, env_db, second, RETRY_KEEP_TOLERANCE)
        if retry is None:
            retry = reentry.double(result, lp, frame, env_db, second, RETRY_REPEAT_PENALTY)
        if retry is None and TRUST:
            retry = turns.collapsed(result, lp, frame, env_db, second, letters, RETRY_REPEAT_PENALTY)
        if retry:
            result = retry
        result["_repairs"] = reentry.resolve(
            result, lp, frame, second, letters,
            lambda x, y: _left_out(lp, frame, x, y, env_db), DETOUR_MAX_S)
        if TRUST and not result["_repairs"]:
            result["_repairs"] = reentry.contrast(result, lp, frame, letters, DETOUR_MAX_S)
        if TRUST and not result["_repairs"]:
            retry = reentry.false_starts(result, lp, frame, env_db, second, letters, _follows, DETOUR_MAX_S)
            if retry:
                result, lp = retry
        if TRUST and not result["_repairs"]:
            retry = _isolated_stray(audio, result, lp, frame, env_db, second, letters)
            if retry:
                result, lp = retry
        if not result["_repairs"]:
            other = foreign.leave_out(result, lp, frame, env_db, second, letters)
            if other is None and TRUST:
                other = foreign.response(result, lp, frame, env_db, second, audio, _letter_centers)
            if other:
                result, lp, spans = other
                result["_repairs"] = [(a, b, why, None) for a, b, why in spans]
        if TRUST and not result["_repairs"]:
            more = turns.left_out(result, lp, frame, env_db, second, letters, _follows,
                                  TRUST_QUIET_DB, RETRY_KEEP_TOLERANCE)
            if more:
                result, lp = more
                result["_repairs"] = []
            joint = turns.confirm(result, frame, env_db, second, letters,
                                  RETRY_KEEP_TOLERANCE, RETRY_REPEAT_PENALTY)
            if joint:
                result, lp = joint, second()
            else:
                again = turns.terminal(audio, result, frame, env_db, second, letters, RETRY_KEEP_TOLERANCE)
                if again:
                    result, lp, frame = again
                else:
                    result["_second"], result["_letters"] = second, letters
    result["_lp"], result["_witness"] = lp, witness
    check = None
    if result["status"] == "aligned" and result["words"]:
        inv = AP._inverse()
        heard = [(t * frame, inv[i]) for t, i in AP.greedy(lp)]
        joint = second_reading or "jointRepeat" in result.get("witness", {})      # read from the second model
        check = {"model": PHONE_WITNESS if joint else PH.model_id(), "device": PH.device(), "selfCheck": True,
                 **PH.compare(heard, duration, result.pop("_phoneWords", result["words"]), P.word_arabic, spoken=True)}
    return result, check, frame


PREVIEW_HEAD = 0.5   # unexplained speech starting this close to the clip start may be a hook


def _head_unexplained(result: dict) -> bool:
    """Unexplained speech near the clip start or before the first shown ayah word."""
    first = next((w["start"] for w in result.get("words", []) if not P.is_formula(w["key"])), 0.0)
    return any(float(sp.split(" ")[0].split("-")[0]) <= max(PREVIEW_HEAD, first)
               for sp in result.get("unexplainedSpeech", []))


def _head_end(result: dict) -> float | None:
    """End of the speech near the clip start the decoder left unexplained."""
    first = next((w["start"] for w in result.get("words", []) if not P.is_formula(w["key"])), 0.0)
    spans = [tuple(map(float, sp.split(" ")[0].split("-"))) for sp in result.get("unexplainedSpeech", [])]
    ends = [b for a, b in spans if a <= max(PREVIEW_HEAD, first)]
    return max(ends) if ends else None


RETRY_KEEP_TOLERANCE = 0.3   # s: a word the retry keeps may move this much


def _keeps_body(alt: dict, result: dict) -> bool:
    """The retry may only replace what lay in the original's unexplained opening:
    every word the first decode placed after it is kept, in order, at its time."""
    head = _head_end(result)
    if head is None:
        return False
    body = [w for w in result["words"] if w["start"] >= head - RETRY_KEEP_TOLERANCE / 2]
    if not body or len(alt["words"]) < len(body):
        return False
    kept, before = alt["words"][-len(body):], alt["words"][:-len(body)]
    seq = lambda ws: [(w["key"], w["word"], w.get("cut")) for w in ws]
    return seq(kept) == seq(body) and all(abs(a["start"] - b["start"]) <= RETRY_KEEP_TOLERANCE
                                          and abs(a["end"] - b["end"]) <= RETRY_KEEP_TOLERANCE
                                          for a, b in zip(kept, body)) \
        and all(w["start"] < head + RETRY_KEEP_TOLERANCE for w in before)


def _preview_retry(lp, frame, env_db, result: dict) -> dict | None:
    """Speech at the clip start that the decoder left unexplained may be an opening
    preview: a creator's hook, a later part of the passage placed before its start
    (23:89 «فَأَنَّىٰ تُسْحَرُونَ» before 23:84). The decoder's repeat scope cannot
    jump back that far, so decode once more without the scope. Accepted only when
    the start is then explained, the only return to an earlier ayah is an opening
    preview (_opening_preview: every preview word is recited again), and every word
    the first decode placed after its unexplained opening is kept (_keeps_body)."""
    alt = AP.align_logprobs(lp, frame, env_db, params={"REPEAT_SCOPE": 0})
    if alt["status"] != "aligned" or not alt["words"] or _head_unexplained(alt):
        return None
    order = {k: i for i, k in enumerate(A.assets()[3])}
    length = {k: len(v["words"]) for k, v in P.verses().items()}
    words = [w for w in alt["words"] if not P.is_formula(w["key"])]
    back = [i for i, (x, y) in enumerate(zip(words, words[1:])) if order[y["key"]] < order[x["key"]]]
    if len(back) != 1 or not _opening_preview(words, back[0], order, length):
        return None
    if not _keeps_body(alt, result):
        return None
    alt["recoveredBy"] = "opening preview (decoded without the repeat scope)"
    return alt


def _prayer_retry(lp, frame, env_db, result: dict) -> dict | None:
    """Speech at the clip start that the decoder left unexplained may be a prayer's
    al-Fatiha ending and Āmīn before the passage (2:54, 19:1). Decode once more with
    1:7 and Āmīn chained in front; accepted only when the start is then explained,
    Āmīn is on the decoded path before the passage, and every word the first decode
    placed after its unexplained opening is kept (_keeps_body)."""
    alt = AP.align_logprobs(lp, frame, env_db, prayer=True)
    if alt["status"] != "aligned" or not alt["words"] or _head_unexplained(alt):
        return None
    body = next((i for i, w in enumerate(alt["words"]) if not P.is_formula(w["key"]) and w["key"] != "1:7"), None)
    path = alt["_path"][2]          # the decoded path: a clipped Āmīn at the start is hidden from the words
    if body is None or not any(o["key"] == "formula:amin" and o["start"] < alt["words"][body]["start"] for o in path):
        return None
    if not _keeps_body(alt, result):
        return None
    alt["recoveredBy"] = "prayer: al-Fatiha's end and Āmīn before the passage"
    return alt


def _surah_end_retry(lp, frame, env_db, result: dict, letters, second) -> dict | None:
    """A clip cut into the end of one surah just before the next («وَٱسْجُدْ وَٱقْتَرِب», 96:19,
    before 97:1). Accepted only when those are the surah's own last words, two or more,
    named one by one by the letter model and spelled by the second phoneme model, each heard
    by the main one at least in part, and nothing after them changes."""
    body = next((w for w in result["words"] if not P.is_formula(w["key"])), None)
    if body is None or not body["key"].endswith(":1") or body["word"] or body["key"] == "1:1":
        return None
    surah = int(body["key"].split(":")[0]) - 1
    last = max((k for k in A.assets()[3] if k.startswith(f"{surah}:")), key=lambda k: int(k.split(":")[1]))
    alt = AP.align_logprobs(lp, frame, env_db, prayer=last)
    if alt["status"] != "aligned" or not alt["words"] or _head_unexplained(alt) or not _keeps_body(alt, result):
        return None
    head = [w for w in alt["_path"][2] if w["start"] < body["start"] - RETRY_KEEP_TOLERANCE / 2]
    size = len(PN.table()["ayahs"][last])
    if len(head) < 2 or [(w["key"], w["modelWord"]) for w in head] != [(last, n) for n in range(size - len(head), size)]:
        return None
    said = [h for h, s, e in letters() if (s + e) / 2 < head[-1]["end"]]
    own = [_word_text(w["key"], w["modelWord"]) for w in head]
    q, step = second()
    spelled = AP.skeleton_of(foreign._heard(q, step, 0, head[-1]["end"]))
    text = "".join("".join(AP.word_skeleton(w["key"], w["modelWord"])) for w in head)
    if not all(w["coverage"] for w in head) or SequenceMatcher(None, spelled, text, False).ratio() < SURAH_END_SAME \
            or len(said) != len(own) \
            or not all(h == t or reentry._one_edit(h, t) for h, t in zip(said, own)):
        return None
    alt["recoveredBy"] = "the end of the surah before the passage"
    return alt


SURAH_END_SAME = 0.85


WITNESS_VIEW = "ft:wise-v1-50"   # independent letter model, consulted only for unproven words
WITNESS_MIN_SIMILARITY = 0.75    # merge-aware: 0 of 82 deleted words exceed 0.67
WITNESS_PAD = 0.3
WITNESS_SILENCE_PAD = 0.02   # around the silenced region of the counterfactual (_witness)
# Third witness, after the letter model: uabbas79/quran-phoneme-w2v-bert v4.2.2
# (MIT, pinned in models/qpw2vbert-v4.2.2), a phoneme model trained on more
# reciters and band-limited audio. It completes ayahs from memory (11 labelled
# false passes and twice muaalem's cut-word leaks as the main model), so it only
# scores words muaalem already placed but could not prove, by its deletion margin
# on muaalem's own segmentation. Calibrated 14 December 2026: real muffled words
# in held creator clips median 31; deleted words (627 cut, 40 omissions) at most
# 2 above 35 and 0 omissions above 25.
PHONE_WITNESS = "qpw2v"
PHONE_WITNESS_MIN_MARGIN = 35.0


def _shown_text(key: str, word: int) -> str:
    """Normalised letters of one displayed word, without the space a pause sign after it leaves."""
    return A.norm(P.verses()[key]["words"][word]["arabic"]).strip()


def _word_text(key: str, model_word: int) -> str:
    """Normalised letters of one model word (ayah or formula); '' outside the range."""
    if A.is_formula(key):
        words = A.assets()[1][key]
        return A.norm(words[model_word]) if 0 <= model_word < len(words) else ""
    ayah = PN.table()["ayahs"][key]
    return A.norm(ayah[model_word]["text"]) if 0 <= model_word < len(ayah) else ""


def _uthmani_word(key: str, model_word: int) -> str:
    """One model word's Uthmani text ('' for formulas and outside the ayah)."""
    ayah = None if A.is_formula(key) else PN.table()["ayahs"].get(key)
    return ayah[model_word]["text"] if ayah and 0 <= model_word < len(ayah) else ""


def _own_letters(heard: str, prev: str, word: str, nxt: str) -> float:
    """Share of `word`'s letters that `heard` matches when aligned against the
    canonical context prev+word+next: a heard neighbour (الرحيم for الرحمن) or
    a fusion with a neighbour (بسمال for الله) earns only the letters that fall
    inside the word itself."""
    from difflib import SequenceMatcher
    context, lo = prev + word + nxt, len(prev)
    hi = lo + len(word)
    got = sum(max(0, min(j + n, hi) - max(j, lo))
              for _, j, n in SequenceMatcher(None, heard, context, autojunk=False).get_matching_blocks())
    return got / max(1, len(word))


def _heard_best(heard: list, w: dict, used: set, within: tuple[float, float] | None = None) -> tuple[float, int | None]:
    """Best own-letter score of any heard word at `w`'s own moment (see _own_letters):
    within WITNESS_PAD of its span, and overlapping `within` when given."""
    mw = w["modelWord"]
    prev, word, nxt = (_word_text(w["key"], mw + d) for d in (-1, 0, 1))
    best, pick = 0.0, None
    for i, (h, a, b) in enumerate(heard):
        # its own moment only: a copy of the same word nearby (نور على نور) is not evidence
        if i in used or b < w["start"] - WITNESS_PAD or a > w["end"] + WITNESS_PAD:
            continue
        if within is not None and not (b > within[0] and a < within[1]):
            continue
        score = _own_letters(h, prev, word, nxt)
        if score > best:
            best, pick = score, i
    return best, pick


def _suffix_emission(w, heard, used, q, frame):
    key, n = w["key"], w["modelWord"]
    if not n or A.is_formula(key) or w.get("cut"):
        return None
    word = _word_text(key, n)
    prev = _word_text(key, n - 1)
    if len(word) < 3 or word == prev or not prev.endswith(word):
        return None
    matches = [i for i, (h, a, b) in enumerate(heard)
               if h == word and w["start"] <= a < b <= w["end"]]
    if len(matches) != 1 or matches[0] in used or not agree._heard(w):
        return None
    if agree._spelled(w, agree._free(q, frame, w["start"], w["end"])):
        return matches[0]
    return None


def _silenced_region(w: dict, path: list | None) -> tuple[float, float]:
    """Everything the word could occupy: from the previous path word's end to the next
    one's start (its own span where it has no neighbour on that side)."""
    i = w.get("pathIndex")
    if path is None or i is None:
        return w["start"], w["end"]
    a = min(w["start"], path[i - 1]["end"]) if i > 0 else w["start"]
    b = max(w["end"], path[i + 1]["start"]) if i + 1 < len(path) else w["end"]
    return a, b


def _witness(audio, unproven: list[dict], cache: dict | None = None,
             path: list | None = None) -> tuple[list[dict], dict]:
    """A second, independent acoustic model must hear each word the phoneme model
    could not prove, at that word's own moment. A heard word counts only for the
    target's own letters (see _own_letters), and each heard word confirms at most
    one claim. Runs only when there is such a word.

    Counterfactual (16 Dec 2026): the letter model completes words from context. With
    the word's whole region silenced (`_silenced_region`) it still "heard" 16 of 21 cut
    words it had confirmed at 1.0 (cut-word battery leaks), so a word it still hears
    with its own audio gone was not heard in that audio: not witnessed.
    Both searches are confined to that region (Astra review 4): a heard word wholly
    outside it is not this word's evidence, and only a word still heard inside the
    silenced region vetoes (a genuine copy of the word nearby must not).
    Limit: the letter model also completes fast short real words in silence (17:26 «ذا»,
    102:8 «عن», 19:5 «من», all said per a blind listen), so those hold: an engine weakness."""
    heard = _letters(audio, cache if cache is not None else {})
    used: set[int] = set()
    still, seen = [], []
    for w in sorted(unproven, key=lambda w: w["start"]):
        region = _silenced_region(w, path)
        best, pick = _heard_best(heard, w, used, region)
        if best >= WITNESS_MIN_SIMILARITY:
            without, _ = _heard_best(_letters_silenced(audio, *region, cache or {}), w, set(), region)
            if without >= WITNESS_MIN_SIMILARITY:
                still.append({**w, "witness": round(best, 2), "withoutItsAudio": round(without, 2)})
                continue
            used.add(pick)
            seen.append({**w, "witness": round(best, 2), "withoutItsAudio": round(without, 2)})
        else:
            still.append({**w, "witness": round(best, 2)})
    return still, {"model": WITNESS_VIEW, "device": _letter_device(WITNESS_VIEW), "witnessed": seen,
                   "notWitnessed": still}


def _letters_silenced(audio, a: float, b: float, cache: dict) -> list:
    """The letter model's heard words with a..b (padded) silenced; cache["silenced"]
    may supply them (tests)."""
    if "silenced" in cache:
        return cache["silenced"](a, b)
    quiet = np.asarray(audio, dtype=np.float32).copy()
    quiet[max(0, int((a - WITNESS_SILENCE_PAD) * 16000)):max(0, int((b + WITNESS_SILENCE_PAD) * 16000))] = 0.0
    return _letters(quiet, {})


@lru_cache(None)
def _display_order() -> tuple[list[tuple[str, int]], dict]:
    seq = [(k, i) for k, v in P.verses().items() for i in range(len(v["words"]))]
    return seq, {kw: n for n, kw in enumerate(seq)}


def _letters(audio, cache: dict):
    """Greedy words of the witness letter model, each with the times of its first
    and last emitted piece (not the next word's start). Computed once per job."""
    if "heard" not in cache:
        lp = A.posteriors_view(audio, WITNESS_VIEW)
        if np.isnan(lp).any():
            raise RuntimeError("the letter model gave no valid output")
        frame = len(audio) / 16000 / lp.shape[0]
        vocab, out, cur, first, last, prev = A.assets()[0], [], "", 0, 0, -1
        for t, i in enumerate(lp.argmax(1)):
            i = int(i)
            if i != A.BLANK:
                if i != prev:
                    piece = vocab.get(i, "")
                    if piece.startswith("▁"):
                        if cur:
                            out.append((A.norm(cur), first * frame, (last + 1) * frame))
                        cur, first = piece[1:], t
                    else:
                        cur += piece
                last = t
            prev = i
        if cur:
            out.append((A.norm(cur), first * frame, (last + 1) * frame))
        cache["frame"] = frame
        cache["heard"] = [h for h in out if h[0]]
    return cache["heard"]


def _letter_centers(audio):
    """Locate emissions on their own grid before comparing to phone times.
    The support of an entire letter frame can straddle a phone boundary."""
    cache = {}
    words = _letters(audio, cache)
    half = cache["frame"] / 2
    return [(word, start + half, end - half) for word, start, end in words]


EDGE_GAP = 0.6       # largest silence between recovered words at a faint clip edge
EDGE_BOUNDARY = 0.15  # a cut fragment must touch the clip boundary this closely
ANCHOR_HOLD = 1.0     # a held final vowel sounds on after its letter's single CTC emission


def _recover_edges(audio, result: dict, cache: dict) -> list[dict]:
    """Faint clip edges (an editor's fade): where the phoneme model leaves speech
    unexplained before the first or after the last shown word, the witness letter
    model may hear the canonical words just before or after them. Strict: the
    witness must hear the shown edge word itself, once, inside its own interval
    (the anchor); each recovered word must be heard whole, in canonical order,
    with no gap over EDGE_GAP; only the word the clip boundary cuts may be a
    fragment, and then an exact suffix (head) or prefix (tail) of the canonical
    word touching the boundary. A span is explained only when recovered speech
    reaches its far end. Nothing already shown is added again."""
    words = [dict(w) for w in result["words"]]       # edited copies: the result changes only on success
    if not words:
        return []
    duration = len(audio) / 16000
    spans = [tuple(float(x) for x in sp.split(" ")[0].split("-")) for sp in result.get("unexplainedSpeech", [])]
    seq, at = _display_order()
    text = lambda kw: A.norm(P.verses()[kw[0]]["words"][kw[1]]["arabic"])
    shown = {(w["key"], w["word"]) for w in words}
    heard = _letters(audio, cache)
    added, explained = [], []
    for side in ("head", "tail"):
        edge = words[0] if side == "head" else words[-1]
        if P.is_formula(edge["key"]) or (edge["key"], edge["word"]) not in at:
            continue
        span = next((sp for sp in spans if (sp[0] < edge["start"] if side == "head" else sp[1] > edge["end"])), None)
        if span is None:
            continue
        canon = text((edge["key"], edge["word"]))
        anchors = [i for i, (h, a, b) in enumerate(heard)
                   if a < edge["end"] and b > edge["start"]
                   and _own_letters(h, "", canon, "") >= WITNESS_MIN_SIMILARITY and len(h) <= len(canon) + 2]
        if len(anchors) != 1:
            continue
        k = anchors[0]
        if not edge["start"] - 0.3 <= heard[k][1] < edge["end"] - 0.1:
            continue
        step = -1 if side == "head" else 1
        n, got, j, boundary = at[(edge["key"], edge["word"])], [], k + step, heard[k][1 if side == "head" else 2]
        while 0 <= j < len(heard):
            h, a, b = heard[j]
            gap = boundary - b if side == "head" else a - boundary
            n += step
            if gap > EDGE_GAP or not 0 <= n < len(seq) or seq[n] in shown:
                break
            canon = text(seq[n])
            # a word just shown, said again, is not the next one («ٱرْجِعُوا۟ فَٱرْجِعُوا۟», 24:28; 64:3)
            if h != canon.strip() and h in {text(seq[m]).strip() for m in range(max(0, n - 3), min(len(seq), n + 4))
                                            if seq[m] in shown}:
                break
            if h == canon or (len(h) >= 3 and _own_letters(h, "", canon, "") >= 0.85 and abs(len(h) - len(canon)) <= 1):
                got.append((seq[n], a, b, None))
            elif 2 <= len(h) < len(canon) and h == (canon[-len(h):] if side == "head" else canon[:len(h)]) \
                    and (a <= EDGE_BOUNDARY if side == "head" else b >= duration - EDGE_BOUNDARY):
                got.append((seq[n], a, b, side))
                break
            else:
                break
            boundary = a if side == "head" else b
            j += step
        if not got:
            continue
        for kw, a, b, cut in got:
            added.append({"key": kw[0], "word": kw[1], "start": round(a, 3), "end": round(b, 3), "confidence": 1.0,
                          "coverage": 1.0, "support": 1.0, "heardRequired": True, "witness": WITNESS_VIEW,
                          **({"cut": cut} if cut else {})})
        # explained only when recovered words and the anchor cover the span end to end
        reach = got[-1][1] if side == "head" else got[-1][2]
        if side == "head":
            covered = reach <= span[0] + 0.3 and heard[k][2] >= span[1] - ANCHOR_HOLD
        else:
            covered = reach >= span[1] - 0.3 and heard[k][1] <= span[0] + EDGE_GAP
        if covered:
            explained.append(span)
        if side == "head":                            # in the faint region the anchor's onset wins
            edge["start"] = round(max(edge["start"], heard[k][1]), 3)
    if added:
        merged = sorted(words + added, key=lambda w: w["start"])
        for x, y in zip(merged, merged[1:]):          # monotonic, non-overlapping
            if y["start"] < x["end"]:
                x["end"] = y["start"]
        if any(w["end"] <= w["start"] for w in merged):
            return []                                 # nothing changed: the hold stands
        result["words"] = merged
        result["unexplainedSpeech"] = [sp for sp in result["unexplainedSpeech"]
                                       if tuple(float(x) for x in sp.split(" ")[0].split("-")) not in explained]
    return added


def _letter_device(view: str = "") -> str:
    """The device a letter view uses: torch views read QP_TORCH_DEVICE; the
    original ONNX views ("full", windowed) run on the CPU session."""
    if view == "torch" or view.startswith(("tw", "ft:")):
        return os.environ.get("QP_TORCH_DEVICE", "cuda")
    return "cpu (onnx)"


def _previous_ayah_restart(words: list[dict], k: int, order: dict, length: dict) -> bool:
    """words[k] -> words[k+1] is a reciter's restart of the previous ayah: the ayah
    just left was recited whole (its first through last word, in one run), the
    jump lands on the first word of the ayah just before it in the same surah, and
    that ayah is then recited whole again. A spliced or skipped passage fails."""
    x, y = words[k], words[k + 1]
    if not (y["word"] == 0 and order[y["key"]] == order[x["key"]] - 1
            and y["key"].split(":")[0] == x["key"].split(":")[0]
            and x["word"] == length[x["key"]] - 1):
        return False
    a = k
    while a > 0 and words[a - 1]["key"] == x["key"]:
        a -= 1
    z = k + 1
    while z + 1 < len(words) and words[z + 1]["key"] == y["key"]:
        z += 1
    left, again = words[a:k + 1], words[k + 1:z + 1]
    return (words[a]["word"] == 0 and words[z]["word"] == length[y["key"]] - 1
            and {w["word"] for w in left} == set(range(length[x["key"]]))
            and {w["word"] for w in again} == set(range(length[y["key"]]))
            and not any(w.get("cut") for w in left + again))


def _successor(p: tuple, ayahs: list, length: dict) -> tuple:
    o, w = p
    return (o, w + 1) if w + 1 < length[ayahs[o]] else (o + 1, 0)


RETURN_SURE = 0.9     # posterior of a single word said again as the clip ends


def _rerecited_restart(words: list[dict], k: int, order: dict, length: dict) -> bool:
    """words[k] -> words[k+1] goes back to text already recited in this clip and
    recites it again, continuously, up to the word it left: a reciter's return
    for emphasis or breath (11:42-43, 104:5-6, confirmed by a blind listener).
    The landing word was said before the jump, every word from it to the left
    word is said again in order (inner repeats allowed), nothing outside that
    span is said in between, and no word involved is cut. A splice lands on text
    the clip has not recited yet (36 of 36 spliced files), so it never qualifies.
    The clip may end before the return is complete (32:16-17, then 32:16 again to its
    end, 22 Dec 2026): what it says until then is still the text already recited."""
    pos = lambda w: (order[w["key"]], w["word"])
    x, y = words[k], words[k + 1]
    # the clip's own start may have cut its first word
    if pos(y) not in {pos(w) for n, w in enumerate(words[:k]) if not w.get("cut") or not n and w["cut"] == "head"}:
        return False
    ayahs = sorted(order, key=order.get)
    span, (a, i), (b, j) = set(), pos(y), pos(x)
    for o in range(a, b + 1):
        if ayahs[o].split(":")[0] != y["key"].split(":")[0]:
            return False
        span |= {(o, w) for w in range(i if o == a else 0, (j if o == b else length[ayahs[o]] - 1) + 1)}
    seen, prev = set(), None
    for w in words[k + 1:]:
        if w.get("cut") and not (w is words[-1] and w["cut"] == "tail") or pos(w) not in span:
            return False
        # in order: the next canonical word, or an inner repeat back within the span
        if prev is not None and pos(w) > prev and pos(w) != _successor(prev, ayahs, length):
            return False
        seen.add(pos(w))
        prev = pos(w)
        if pos(w) == pos(x):
            return seen == span
    # «وَلَا أَنتُمْ عَابِدُونَ» is 109:3 and 109:5: after 109:4 it may as well be the verse ahead
    said = [_word_text(ayahs[o], n) for o, n in sorted(seen)]       # its own inner repeats aside
    for o in range(b, min(len(ayahs), b + 3)):
        if ayahs[o].split(":")[0] == y["key"].split(":")[0]:
            line = [_word_text(ayahs[o], n) for n in range(length[ayahs[o]])]
            if any(line[n:n + len(said)] == said for n in range(j + 1 if o == b else 0, len(line))):
                return False
    # one word alone must be heard whole: the decoder can force a lone word anywhere
    return {pos(w) for w in words[:k + 1]} >= seen and (len(seen) > 1 or
            not words[-1].get("cut") and words[-1].get("coverage") == 1 and words[-1].get("confidence", 0) >= RETURN_SURE)


def _lost_return(words: list[dict], letters) -> list[dict]:
    """The clip's last one or two words, when they go back into text already passed and end
    before the word they left. Another verse's first words decode that way (102:5 after 2:246,
    the edge attack of 22 Dec 2026), so the letter model must have written them too. A
    phrase said again up to where it was left (69:33, 101:11) is a repeat and stays."""
    pos = lambda w: _position(w["key"], w["word"])
    k = next((k for k in range(len(words) - 1, max(0, len(words) - 3), -1) if pos(words[k]) <= pos(words[k - 1])), 0)
    if not k or _longest_run(words[:k]) < MIN_QURAN_RUN or pos(words[-1]) >= pos(words[k - 1]):
        return []                    # nor without enough before it to stand alone (1:4, 87:2 cut in a repeat)
    tail, since = words[k:], words[k - 1]["end"]
    heard, said = [x for x in letters() if (x[1] + x[2]) / 2 <= tail[-1]["end"] + 0.3], []
    for h, s, e in heard:
        # a token that began with the word before and ran on into the return counts as well
        # (models differ by a frame or two on where a word starts)
        at, own = max(since, tail[0]["start"] - 0.3), _spellings(words[k - 1])
        if ((s + e) / 2 >= at or (s + e) / 2 >= at - AP.OWN_PAD and h not in own
                or e > tail[0]["start"] and any(h.startswith(x) and h != x for x in own)):
            said.append(h)
    if _written(words[k - 1], tail, said):
        return []
    # the clip ends just into the next word (103:1 said again, then «إِ»): only that is unread
    if tail[-1].get("cut") == "tail" and len(tail) > 1 and _written(words[k - 1], tail[:-1], said, tail[-1]):
        return tail[-1:]
    return tail


def _spellings(w: dict) -> set[str]:
    """A word as shown or as the letter model spells it: «بَعْدَ مَا» is one word there (8:6)."""
    return ({_shown_text(w["key"], w["word"]).replace(" ", "")} | {A.norm(h) for h, at in
            zip(A.assets()[1][w["key"]], A.model_to_corpus(w["key"])) if at == (w["word"],)}) - {""}


def _written(before: dict, tail: list[dict], said: list[str], begun: dict | None = None) -> bool:
    """The letter model wrote the words `tail`, next to each other. It may join words
    («اللهالصمد», or «يولدالله» with the word before), but never split one («مَا لَهُۥ» 52:8 is not
    «مَالَهُۥ» 104:3), nor may what it joined be another word («وَإِنَّهُمْ» 26:55, «وَإِنْ هُمْ» 2:78).
    With `begun`, they stand first and only the beginning of that word follows."""
    if not said:
        return False
    text, known, cut = "".join(said), AP._word_seq()[3], tail[-1].get("cut") == "tail"
    edges = [0, *accumulate(map(len, said))]
    tokens = [(a, b) for a, b, h in zip(edges, edges[1:], said) if h in known]
    run_in = {len(x) for x in _spellings(before) if said[0].startswith(x) and x != said[0] and said[0] not in known}
    for own in product(*map(_spellings, tail)):
        whole = "".join(own)
        for at in run_in | set(edges[:1] if begun else edges[:-1]):
            ends = {at + n for n in (0, *accumulate(map(len, own)))}
            until = at + len(whole)
            if text.startswith(whole, at):
                if not (any(x.startswith(text[until:]) and x != text[until:] for x in _spellings(begun)) if begun else until in edges):
                    continue
            # The clip ends inside the last word: its beginning is written.
            elif not (cut and whole.startswith(text[at:])
                      and len(text) - at >= len(whole) - len(own[-1]) + (3 if len(tail) == 1 else 2)):
                continue
            if all(e in ends for e in edges if at < e < min(until, len(text))) \
                    and not any(a < e < b for a, b in tokens + ([(at, edges[1])] if 0 < at < edges[1] and said[0][at:] in known else [])
                                for e in ends | ({until} if begun else set())):
                return True
    return False


def _slip_corrected(result: dict, span: tuple[float, float], streams, letters: list) -> bool:
    """A word said one letter wrong and at once said right («إِنَّكَ إِنِّي», 27:10) sounds like a
    hidden repeat of it. The letter model must spell just those two in the word's time, and
    both phoneme models hear the wrong letter before the right word, and only two attacks."""
    w = next((w for w in result["words"] if w["start"] <= span[0] + 0.1 and span[1] - 0.1 <= w["end"]), None)
    said = [x for x in letters if span[0] <= (x[1] + x[2]) / 2 < span[1]]
    if w is None or len(said) != 2 or said[1][0] != _word_text(w["key"], w.get("modelWord", w["word"])):
        return False
    (slip, since, _), (word, until, _) = said
    odd = set(slip) - set(word)
    if len(slip) != len(word) or len(odd) != 1 or not reentry._one_edit(slip, word) or not odd <= AP.CONSONANTS:
        return False
    own = AP.word_skeleton(w["key"], w.get("modelWord", w["word"]))
    for s in streams:
        heard = [(t, ch) for t, ch, _ in reentry._events(*s) if span[0] - 0.1 <= t < span[1]]
        if not any(ch in odd and since <= t < until + 0.1 for t, ch in heard) \
                or sum(ch == own[0] for _, ch in heard) != 2 * own.count(own[0]):
            return False
    return True


def _consonants(phonemes) -> str:
    """Their consonants, a doubled one once; the same one after a vowel again: «حُدُو» is not «حُدُودُ»."""
    out, vowel = "", False
    for c in map(AP._skel_char, phonemes):
        if c and (vowel or not out.endswith(c)):
            out += c
        vowel = not c
    return out


def _whole_copies(events: list[tuple[float, str]], whole: set[str], breath: float) -> int:
    """How often `events` say a word whole. Two copies may share a letter («بِرَبِّ بِرَبِّ»), but not
    one that comes after a breath: it begins the second («مَقَا... مَقَامٌ», 37:164)."""
    at = [n for n in range(len(events)) if len(_consonants([ch for _, ch in events[:n + 1]]))
          > len(_consonants([ch for _, ch in events[:n]]))]
    found = [(m.start(), m.start() + len(m[1])) for m in
             re.finditer(f"(?=({'|'.join(sorted(whole, key=len, reverse=True))}))", _consonants([ch for _, ch in events]))]
    return len(found) - sum(b0 < a1 and events[at[b0]][0] - events[at[b0] - 1][0] > breath
                            for (_, a1), (b0, _) in zip(found, found[1:]))


BREATH = 0.5, 0.25   # s between two sounds that no elongation inside the word explains; where the letter model wrote a beginning


def _broken_off(result: dict, span: tuple[float, float], streams, letters: list) -> bool:
    """A word choked on and at once said whole («فَلَـ... فَلَهُمْ», 32:19). Between the word before
    and the whole one both phoneme models hear its beginning and no more than one other
    consonant; never the whole word, which is a repeat to show."""
    k = next((k for k, w in enumerate(result["words"]) if w["start"] <= span[0] + 0.1 and span[1] - 0.1 <= w["end"]), 0)
    if not k or any("modelWord" not in w for w in result["words"][k - 1:k + 1]) \
            or not _follows(result["words"][k - 1], result["words"][k]):
        return False
    a, w = result["words"][k - 1]["end"], result["words"][k]
    b, at = w["start"], (w["key"], w.get("modelWord", w["word"]))
    form, text = "".join(AP.word_form(*at)), _word_text(*at)
    # its consonants run on or stopped at, written as the streams are: «لِلَّهِ» has one ل there
    whole = {_consonants(PN._collapse(PN.table()["ayahs"][at[0]][at[1]][f])) for f in ("wasl", "stop")}
    own = _consonants(form)
    if w.get("coverage") != 1 or not BROKEN_OFF[0] <= b - a <= BROKEN_OFF[1] \
            or any(not text.startswith(h) or h == text for h, s, e in letters if a <= (s + e) / 2 < b) \
            or sum(h == text for h, s, e in letters if a <= (s + e) / 2 < w["end"]) > 1:
        return False
    begun_there = any(a <= (s + e) / 2 < b for _, s, e in letters)
    for s in streams:
        # its last letter may stand right before the second copy, or after the start that copy was
        # given: whole, it is a repeat to show
        events = [(t, ch) for t, ch, _ in reentry._events(*s) if a <= t < w["end"]]
        if _whole_copies(events, whole, BREATH[begun_there]) > 1 or _consonants([ch for t, ch in events if t < b]).startswith(tuple(whole)):
            return False
        heard = "".join(PN._collapse("".join(ch for t, ch, _ in reentry._events(*s) if a <= t < b - 0.1)))
        begun = len(os.path.commonprefix([heard, form]))
        said = _consonants(heard)
        if begun < 3 or len(said) > len(_consonants(form[:begun])) + 1 or len(said) >= len(own):
            return False
    return True


BROKEN_OFF = (0.4, 2.0)      # s the first try and the breath after it take


def _opening_preview(words: list[dict], k: int, order: dict, length: dict) -> bool:
    """words[k] -> words[k+1] ends an opening preview: a creator's hook, a later
    part of the recitation placed before its start (99:4-5 before 99:1, confirmed
    by a blind listener). It is the clip's first return to an earlier ayah; the
    words before it run on in canonical order (inner repeats allowed) and every
    one of them is recited again after it, so each subtitle is still the text
    heard. A splice of two passages, or of a recitation's halves swapped, has
    opening text that is never recited again (36 of 36 spliced files)."""
    pos = lambda w: (order[w["key"]], w["word"])
    head, rest = words[:k + 1], words[k + 1:]
    if any(order[b["key"]] < order[a["key"]] for a, b in zip(head, head[1:])):
        return False            # not the first return
    ayahs = sorted(order, key=order.get)
    said = {pos(head[0])}
    for a, b in zip(head, head[1:]):
        if pos(b) > pos(a) and pos(b) != _successor(pos(a), ayahs, length):
            return False        # the preview skipped words
        if pos(b) <= pos(a) and pos(b) not in said:
            return False        # a return inside the preview lands on text it never said
        said.add(pos(b))
    # the clip's own edges may cut the preview's first and last word
    if any(w.get("cut") for w in head[1:-1]) or head[0].get("cut") == "tail" or head[-1].get("cut") == "head":
        return False
    again = {pos(w) for w in rest if not w.get("cut")}
    return all(pos(w) in again for w in head)


MIN_SECONDS = 1.0     # shorter audio cannot hold a verifiable passage
MAX_SECONDS = 360.0   # longer inputs are held before inference (decoder memory grows with length)


# Both acoustic models fill a predictable short word ("fi", "illa", "wa-ma") in
# from context even over digital silence, with full coverage and the witness's
# agreement. A word must therefore sound: its upper-quartile level may not sit
# more than this far below the quieter side's speech. Real interior
# words in 236 passing clips: lowest -9.3 dB (10,143 words); words deleted and
# replaced by background that still passed: -15.0 dB and quieter.
GPU_WAITS = (5, 30, 120)   # s between tries when the GPU has no memory left
TIME_LIMIT = 900           # s for one try; the slowest job measured took 57 s (two jobs on one GPU)
TRY_WAITS = (10, 60)       # s before the second and the third try of a job the machine failed
STALE_S = 86400            # a private copy this old belongs to a worker that was killed
TRUNCATED_SECONDS = 0.5   # decoded audio this much shorter than the container declares: damaged file
PRESENCE_DB = 12.0
# Up to this far below the voice, only a word near the clip's own background is silence: a quick
# soft «مِنْ» (28:15) lies 12.8 dB below its neighbours but 44 dB above the background.
# Cut words that only this rule holds lie within 6 dB of the background, or beyond 15 dB.
PRESENCE_SURE_DB = 15.0
BACKGROUND_DB = 20.0
# A run of filled-in words can shield itself from the local test, so a word also
# holds this far below the clip's speech level (90th percentile of all frames).
# Real interior words: lowest -18.1 dB below it (a softly recited 71:5).
PRESENCE_CLIP_DB = 25.0


def _silent_words(words: list[dict], env_db: np.ndarray, *, include_soft=False) -> list[dict]:
    """Interior ayah words whose claimed span is far quieter than the speech on
    both sides, or than the clip's speech. Each side's level is the louder of its
    two nearest words, so two adjacent filled-in words cannot vouch for each other."""
    hop = A.ENV_HOP
    ws = [w for w in words if not P.is_formula(w["key"])]
    def level(w):
        a = int(round(w["start"] / hop))
        seg = env_db[a:max(a + 1, int(round(w["end"] / hop)))]
        return float(np.percentile(seg, 75)) if len(seg) else -200.0
    lv = [level(w) for w in ws]
    speech = float(np.percentile(env_db, 90)) if len(env_db) else 0.0
    sound = env_db[env_db > -90]       # not digital silence
    background = float(np.percentile(sound, 2)) if len(sound) else speech
    below = lambda i: min(max(lv[max(0, i - 2):i]), max(lv[i + 1:i + 3])) - lv[i]
    quiet = [i for i in range(1, len(ws) - 1) if below(i) > PRESENCE_DB or lv[i] < speech - PRESENCE_CLIP_DB]
    if include_soft:
        return [ws[i] for i in quiet]
    soft = [i for i in quiet if below(i) <= PRESENCE_SURE_DB and lv[i] >= max(background + BACKGROUND_DB,
                                                                             speech - PRESENCE_CLIP_DB)]
    return [ws[i] for i in quiet if i not in soft or len(soft) > 1]     # two or more: a phrase may be gone


def _voiced_peak(w, env_db, voice, bounds):
    """An isolated soft word must still contain a voiced, speech-level burst.
    Average dB over a letter frame so one loud click cannot supply the peak."""
    i, j = (round(w[k] / A.ENV_HOP) for k in ("start", "end"))
    levels = env_db[i:j]
    width = round(0.08 / A.ENV_HOP)   # one letter frame, two voicing windows
    if len(levels) < width or not np.all(levels > -90):
        return False
    # A fade or end slate must not lower either reference.
    a, b = (round(t / A.ENV_HOP) for t in bounds)
    refs = (env_db, env_db[a:b])
    speech = max(np.percentile(x, 90) for x in refs)
    floor = max(np.percentile(x[x > -90], 2) for x in refs)
    if np.percentile(levels, 75) < max(speech - PRESENCE_CLIP_DB, floor + 6):
        return False
    # As in tails, require periodicity. Each 40 ms voicing window
    # must lie entirely inside the candidate burst.
    burst = np.convolve(levels, np.ones(width) / width, "valid")
    count = width - round(0.04 / T.HOP) + 1
    periodicity = np.convolve(voice[i:j - width + count], np.ones(count) / count, "valid")
    # Demand a change of at least a factor of two in amplitude, even over a tonal bed.
    return bool(np.ptp(burst) >= 6 and np.any((burst >= speech - PRESENCE_DB) & (periodicity > 0.4)))


def _soft_words(silent, result, path, lp, frame, env_db, voice):
    """All or none. Independently decode only for isolated, voiced dips.
    A forced alignment and even an exact letter word can both fill silence."""
    if (not result.get("_second") or any("modelWord" not in w for w in silent) or any(result.get(k) for k in turns.BLOCK)
            or result.get("unprovenWords") or len(path) < TRUST_WORDS):
        return False
    bounds = result["words"][0]["start"], result["words"][-1]["end"]
    occurrence = lambda w: (w["key"], w["modelWord"], w["start"], w["end"])
    quiet = set(map(occurrence, silent))
    indices = {i for i, w in enumerate(path) if occurrence(w) in quiet}
    if len(indices) != len(silent):
        return False
    for i in indices:
        if (not i or i + 1 == len(path) or i + 1 in indices
                or not _follows(path[i - 1], path[i]) or not _follows(path[i], path[i + 1])
                or not _voiced_peak(path[i], env_db, voice, bounds)):
            return False
    q = result["_second"]()
    ref = AP.align_logprobs(q, frame, env_db)
    if ref.get("status") != "aligned" or any(ref.get(k) for k in turns.BLOCK):
        return False
    other = ref["_path"][2]
    main, second = reentry._events(lp, frame), reentry._events(q, frame)
    letters = result["_letters"]()
    for i in indices:
        w = path[i]
        y = turns.match(w, other, RETRY_KEEP_TOLERANCE)
        if not y or not turns.spoken(w, main) or not turns.spoken(y, second):
            return False
        # Both ends of the exact token must fall in the common interval.
        left, right = max(w["start"], y["start"]), min(w["end"], y["end"])
        text = _word_text(w["key"], w["modelWord"])
        if [h for h, a, b in letters if left <= a and b < right] != [text]:
            return False
    return True


# s the sound may start before the first video frame. Saving a video can hold its first frames
# back by two or three (33:33: 0.066 s); subtitles that far off cannot be seen to be.
MAX_LATE_VIDEO = 0.1


def _late_video(lead: float) -> str | None:
    if round(lead, 3) < -MAX_LATE_VIDEO:
        return f"audio starts {-lead:.2f} s before the first video frame (clocks cannot be reconciled)"
    return None


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _slipped_words(words, slips):
    """A bad copy cannot erase a later correction. A model word may
    cover several display words, or only part of a joined display word."""
    groups = {}
    for x in slips:
        groups.setdefault((x["key"], x["modelWord"], x.get("copy", 0)), []).append(x)
    bad = []
    for (key, mw, _), group in groups.items():
        if len(group) < 2:
            continue
        span = group[0].get("copySpan")
        if not span:
            return None  # no occurrence anchor, unsafe to remove by ID
        targets = PN.corpus_map(key)[mw]
        found = [w for w in words if w["key"] == key and w["word"] in targets
                 and w["start"] < span[1] - 0.001 and w["end"] > span[0] + 0.001]
        if not found or len({w["word"] for w in found}) != len(found):
            return None
        bad.extend(found)
    return bad


def _spans(texts: list[str]) -> list[tuple[float, float]]:
    return [tuple(map(float, x.split(" ")[0].split("-"))) for x in texts]


def _merge(spans) -> list[tuple[float, float]]:
    out: list[list[float]] = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1] + 0.05:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(round(a, 3), round(b, 3)) for a, b in out]


def _longest_run(words: list[dict], gaps=()) -> int:
    """Longest stretch of shown ayah words that follow each other in the mushaf
    with no untitled gap between them."""
    order = {k: i for i, k in enumerate(A.assets()[3])}
    length = {k: len(v["words"]) for k, v in P.verses().items()}
    best = run = 0
    prev = None
    for w in (w for w in words if not P.is_formula(w["key"])):
        follows = prev is not None and (
            (w["key"] == prev["key"] and w["word"] == prev["word"] + 1) or
            (order.get(w["key"], -9) == order.get(prev["key"], -9) + 1 and w["word"] == 0
             and prev["word"] == length.get(prev["key"], 0) - 1)) and \
            not any(g0 < w["start"] + 0.05 and g1 > prev["end"] - 0.05 for g0, g1 in gaps)
        run = run + 1 if follows else 1
        best, prev = max(best, run), w
    return best


def _position(key: str, word: int) -> int:
    order = {k: i for i, k in enumerate(A.assets()[3])}
    return order[key] * 1000 + word


def _stray(lp, frame: float, env_db, span: tuple[float, float], words: list[dict]) -> str | None:
    """Where a stretch the decoder left unplaced reads, decoded on its own, when that is
    other Quran text than the passage expects there; None when it reads nothing sure,
    or reads the expected text (from the previous ayah's start to the next shown word)."""
    a, b = span
    if lp is None:
        return None
    i, j = max(0, int((a - STRAY_PAD) / frame)), min(len(lp), int((b + STRAY_PAD) / frame) + 1)
    if (j - i) * frame < 1.0:
        return None
    env = None if env_db is None else env_db[int(i * frame / A.ENV_HOP):int(j * frame / A.ENV_HOP)]
    sub = AP.align_logprobs(lp[i:j], frame, env)
    said = [w for w in sub.get("words", []) if not P.is_formula(w["key"])]
    if sub.get("status") != "aligned":
        return None
    # Only a clean, unambiguous reading identifies a stray (review 15 Dec, Astra): any
    # unproven, squeezed or repeated word, unplaced speech, or a second region scoring
    # close to it means the stretch is not identified, and the clip holds.
    if any(sub.get(k) for k in ("unprovenWords", "compressedWords", "hiddenRepeats", "absentWords", "restartSubstitutions",
                                 "unexplainedSpeech", "incompleteFormulas")):
        return None
    ayah = [w for w in words if not P.is_formula(w["key"])]
    before = [w for w in ayah if w["end"] <= a + 0.1]
    after = [w for w in ayah if w["start"] >= b - 0.1]
    order = A.assets()[3]
    lo = _position(order[max(0, order.index(before[-1]["key"]) - 1)], 0) if before else None
    hi = _position(after[0]["key"], after[0]["word"]) if after else None
    expected = lambda w: (lo is None or _position(w["key"], w["word"]) >= lo) and \
        (hi is None or _position(w["key"], w["word"]) <= hi)
    # The foreign words themselves, inside the stretch (not its padding), must make
    # the run: a missed repeat of the expected words with one word beyond them does
    # not (review 15 Dec, Astra).
    t0 = i * frame
    foreign = [w for w in said if not expected(w) and a <= t0 + (w["start"] + w["end"]) / 2 <= b]
    if _longest_run(foreign) < STRAY_MIN_RUN:
        return None
    # A copy of words the clip shows elsewhere is a repeat the decoder missed, not a stray.
    shown = {(w["key"], w["word"]) for w in ayah}
    if _longest_run([w for w in foreign if (w["key"], w["word"]) not in shown]) < STRAY_MIN_RUN:
        return None
    # Other places with the same words (lahu mulku-s-samawat: 5:120, 57:2) do not
    # matter, unless one of them reaches into the expected text itself.
    surah = ayah[0]["key"].split(":")[0] if ayah else ""
    for alt in sub.get("ambiguousWith", []):
        keys = alt.split("..")
        if keys[0].split(":")[0] != surah:
            continue
        a0, a1 = _position(keys[0], 0), _position(keys[-1], 999)
        if (hi is None or a0 <= hi) and (lo is None or a1 >= lo):
            return None
    return f"{foreign[0]['key']}:{foreign[0]['word']}-{foreign[-1]['key']}:{foreign[-1]['word']}"


DETOUR_MAX_WORDS = 6   # a detour longer than this is not a slip of the reciter's
DETOUR_MAX_S = 6.0
DETOUR_MIN_WORDS = 2   # one common word between two runs is as likely the decoder's


SLIP_MAX_S = 5.0


def _slip_within(words: list[dict], a: float, b: float) -> bool:
    """A stray is the reciter's slip, all of it, only when short and with one ayah on both sides
    (30:40, a phrase of 35:3 said and corrected); a spliced passage is neither."""
    before = [w["key"] for w in words if w["end"] <= a + 0.5]
    after = [w["key"] for w in words if w["start"] >= b - 0.1]
    return b - a <= SLIP_MAX_S and bool(before and after) and before[-1] == after[0]


def _next_key(w: dict) -> tuple[str, int] | None:
    """The word of the Quran after a displayed one, across a verse's edge."""
    if w["word"] + 1 < len(P.verses()[w["key"]]["words"]):
        return w["key"], w["word"] + 1
    order = A.assets()[3]
    i = order.index(w["key"]) + 1
    return (order[i], 0) if i < len(order) else None


def _detours(ayah: list[dict]) -> list[tuple[int, int]]:
    """Index ranges of short runs of words from elsewhere that the reciter said and then
    left, picking the passage up again where they had been (23:88: «سَيَقُولُونَ لِلَّهِ»,
    the next ayah's opening, said early; two listeners heard the jump and the return).
    A run is a detour only when the words on both sides belong to one line of the
    passage and the run's own words are outside that line: it is the reciter's mistake,
    and its words are left untitled."""
    pos = [_position(w["key"], w["word"]) for w in ayah]
    runs, a = [], 0
    for i in range(1, len(ayah) + 1):
        if i == len(ayah) or pos[i] not in (pos[i - 1], pos[i - 1] + 1):
            runs.append((a, i - 1))
            a = i
    out = []
    for (pa, pb), (a, b), (na, _) in zip(runs, runs[1:], runs[2:]):
        line = (pos[pa], pos[pb] + 1)
        if not line[0] <= pos[na] <= line[1]:
            continue
        if any(line[0] <= pos[k] <= line[1] for k in range(a, b + 1)):
            continue
        # running straight on into the passage: the reciter went back, he did not stray
        if _next_key(ayah[b]) == (ayah[na]["key"], ayah[na]["word"]):
            continue
        if not DETOUR_MIN_WORDS <= b - a + 1 <= DETOUR_MAX_WORDS or ayah[b]["end"] - ayah[a]["start"] > DETOUR_MAX_S:
            continue
        if out and out[-1][1] >= pa:     # overlapping classifications: none is sure
            return []
        out.append((a, b))
    return out


def _worded_as_before(ayah: list[dict], streams, letters) -> list[tuple[int, int]]:
    """Index ranges where the reciter said words just recited in place of the next one, which ends
    like them, and went on after it: «وَٱلَّذِينَ إِذَا تُلِيَتْ» for «وَإِذَا تُلِيَتْ» (8:2, after «ٱلَّذِينَ إِذَا
    ذُكِرَ»). Both phoneme models and the letter model must hear just those words there."""
    out = []
    for a in range(1, len(ayah) - 2):
        x = ayah[a - 1]
        b = next((b for b in (a + 1, a + 2) if b + 2 < len(ayah) and ayah[b + 1]["word"] == x["word"] + 2), None)
        if b is None:
            continue
        run, y, z = ayah[a:b + 1], ayah[b + 1], ayah[b + 2]
        if (any(w["key"] != x["key"] or "modelWord" not in w or w.get("cut") or w.get("coverage") != 1 or w.get("support") != 1
                for w in (x, *run, y, z)) or z["word"] != y["word"] + 1
                or run[-1]["word"] >= x["word"]      # said up to where they had been: a repeat, and a word lost
                or any(q["word"] != p["word"] + 1 for p, q in zip(run, run[1:])) or y["start"] - x["end"] > DETOUR_MAX_S):
            continue
        last, missing = _shown_text(x["key"], run[-1]["word"]), _shown_text(x["key"], x["word"] + 1)
        if len(last) < 3 or not missing.endswith(last) or len(missing) > len(last) + 1:
            continue
        rows = PN.table()["ayahs"][x["key"]]
        said = "".join(_consonants(PN._collapse(rows[w["modelWord"]]["wasl"])) for w in run)
        heard = [_consonants([ch for t, ch, _ in reentry._events(*s) if x["end"] + 0.05 <= t < y["start"] - 0.05]) for s in streams]
        written = [h for h, s, e in letters() if x["end"] <= (s + e) / 2 < y["start"]]
        # a «وَ» or «فَ» of its own may open them
        if all(h in (said, "و" + said, "ف" + said) for h in heard) and len(written) == len(run) \
                and all(h in (t, "و" + t, "ف" + t) for h, t in zip(written, (_shown_text(w["key"], w["word"]) for w in run))):
            out.append((a, b))
    return out


@lru_cache(256)
def _sounds(key: str) -> dict[int, list[str]]:
    """The phonemes of each displayed word; four ayahs have two of the model's words in one."""
    out: dict = {}
    for row, at in zip(PN.table()["ayahs"][key], PN.corpus_map(key)):
        if at:
            out.setdefault(at[0], []).extend(PN._collapse(row["wasl"]))
    return out


def _went_on(ayah: list[dict], second, letters) -> list[tuple[dict, dict]]:
    """Returns only the main model reads: right after x it shows y again, while both others read the
    ayah going on there (25:60 «قَالُوا۟ وَمَا ٱلرَّحْمَـٰنُ», shown as «لِلرَّحْمَـٰنِ» once more). They are
    compared up to the first word that tells the two apart (2:185 «بِكُمُ ٱلْعُسْرَ», «بِكُمُ ٱلْيُسْرَ»)."""
    def said(key, run):
        sound = _sounds(key)
        return "".join(_shown_text(key, n).replace(" ", "") for n in run), _consonants([ch for n in run for ch in sound.get(n, ())])

    out = []
    for n, (x, y) in enumerate(zip(ayah, ayah[1:])):
        key, last = x["key"], len(P.verses()[x["key"]]["words"])
        if key != y["key"] or y["word"] > x["word"]:
            continue
        shown = [w["word"] for w in takewhile(lambda w: w["key"] == key, ayah[n + 1:n + 7])]
        on = list(range(x["word"] + 1, min(x["word"] + 7, last)))
        k = next((k for k in range(2, min(len(on), len(shown)) + 1)      # apart in writing and in sound
                  if all(a != b for a, b in zip(said(key, on[:k]), said(key, shown[:k])))), None)
        if k is None:
            continue
        (text, sound), (text_back, sound_back) = said(key, on[:k]), said(key, shown[:k])
        # up to the next word shown: a last letter may be held past the word's end
        since, until = x["end"] - AP.OWN_PAD, ayah[n + k + 1]["start"] if n + k + 1 < len(ayah) else ayah[n + k]["end"] + 0.5
        written = "".join(h for h, s, e in letters() if since < (s + e) / 2 < until)
        heard = _consonants([ch for t, ch, _ in reentry._events(*second) if since < t < until])
        # the shorter one may be the beginning of the other («كَسَبَتْ» of «كَسَبْتُمْ», 2:134)
        if all(a in w and (b in a or b not in w) for a, b, w in ((text, text_back, written), (sound, sound_back, heard))):
            out.append((x, y))
    return out


def _interrupted_next_ayah(ayah, a, b, main, witness):
    """A short false start of the next ayah before repeating a completed ending.
    Only the interrupted speech is left untitled. A whole word, a different
    passage or different cut points in the two free readings cannot qualify."""
    prev, first, last = ayah[a - 1], ayah[a], ayah[b]
    if (any("modelWord" not in w for w in ayah[a - 1:b + 1])
            or first["word"] != 0 or not _follows(prev, first) or last["coverage"] >= 1
            or last["word"] + 1 >= len(P.verses()[last["key"]]["words"])
            or ayah[b + 1]["key"] != prev["key"] or last["key"] != first["key"]):
        return False
    count = prev["word"] - ayah[b + 1]["word"] + 1
    if count < MIN_QURAN_RUN or count > a or b + count >= len(ayah):
        return False
    for x, y in zip(ayah[a - count:a], ayah[b + 1:b + 1 + count]):
        if ((x["key"], x["word"]) != (y["key"], y["word"])
                or any(w["coverage"] != 1 or w["support"] != 1 or w.get("cut") for w in (x, y))):
            return False
    line = ["".join(AP.word_skeleton(w["key"], w["modelWord"])) for w in ayah[a:b + 1]]
    # Split the pauses at their midpoints. A one-frame difference in
    # the restart onset must not borrow the next word's first consonant.
    if ayah[b + 1]["start"] - last["end"] < foreign.PAUSE:
        return False
    start = (prev["end"] + first["start"]) / 2
    end = (last["end"] + ayah[b + 1]["start"]) / 2

    def heard(lp, frame):
        return AP.skeleton_of(foreign._heard(lp, frame, start, end))
    sound = heard(*main)
    # Each stream must hear the initial words and at least two consonants
    # of the last word, with at least two more still missing.
    expected = "".join(line)
    return (len(expected) - len(line[-1]) + 2 <= len(sound) <= len(expected) - 2
            and expected.startswith(sound) and sound == heard(*witness()))


def _between(x: dict, y: dict, limit: int = 40) -> list[tuple[str, int]] | None:
    """Canonical (key, modelWord) strictly between decoded words x and y, in mushaf
    order within one surah; None when y is not ahead of x or more than `limit` apart."""
    if x["key"].split(":")[0] != y["key"].split(":")[0]:
        return None
    order = A.assets()[3]
    rows = PN.table()["ayahs"]
    out, key, w = [], x["key"], x["modelWord"] + 1
    while (key, w) != (y["key"], y["modelWord"]):
        if w >= len(rows[key]):
            i = order.index(key) + 1
            if i >= len(order) or order[i].split(":")[0] != key.split(":")[0]:
                return None
            key, w = order[i], 0
            continue
        out.append((key, w))
        if len(out) > limit:
            return None
        w += 1
    return out


# Voiced audio between x and y that the phoneme model hears as nothing (sung or
# reverberant speech: 24:35 «نُورٍ» held 2.5 s): it may be the "missing" words themselves,
# so it never proves them unsaid. 0.5 s is below every such stretch seen and far below
# what a reciter's skip leaves (review 15 Dec, Astra: an unheard word must not become a gap).
LEFT_OUT_MAX_UNHEARD = 0.5


def _unheard_voiced(lp, frame, env_db, a: float, b: float) -> float:
    """Seconds in [a, b) of speech-level audio where the phoneme model hears no phoneme."""
    if env_db is None or lp is None or b <= a:
        return 0.0
    loud = A.speech_mask(env_db)
    t = np.arange(int(a / frame), min(len(lp), int(b / frame)))
    if not len(t):
        return 0.0
    voiced = loud[np.minimum(len(loud) - 1, (t * frame / A.ENV_HOP).astype(int))]
    return float((voiced & (np.exp(lp[t, 0]) > 0.9)).sum() * frame)


def _left_out(lp, frame, x: dict, y: dict, env_db=None) -> bool:
    """True when the audio shows the reciter went from x straight to y, leaving the
    canonical words between them unsaid (positive evidence, ABSENCE_MIN), and nothing
    voiced but unheard lies between them that could be those words."""
    missing = _between(x, y)
    if lp is None or not missing:
        return False
    if _unheard_voiced(lp, frame, env_db, x["end"], y["start"]) >= LEFT_OUT_MAX_UNHEARD:
        return False
    return AP.absence_margin(lp, frame, x, missing, y) >= ABSENCE_MIN


# Owner (15 December 2026): once the surah, ayah and range are certain, trust the Quran's
# text for a word the models barely hear. Only a repeat, a skipped or misread verse and
# speech that is not in the text still have to be settled by listening.
TRUST = os.environ.get("QP_TRUST", "1") != "0"
TRUST_RUN = 3          # at most this many doubtful words in a row between two heard ones
TRUST_HEARD = 0.7      # share of the decoded ayah words heard on their own: a certain passage
TRUST_WORDS = 8        # ...and at least this many
# Both physical checks are calibrated on 9,304 words of passing creator posts:
TRUST_ROOM = 0.4       # time between the heard neighbours over the time the word needs at the
                       # clip's own pace (no real word is below it; a word cut out often is)
TRUST_QUIET = 0.2      # s of near-silence inside that time (2% of real words; most words
TRUST_QUIET_DB = 20.0  # replaced by background sound have more)


def _follows(a: dict, b: dict) -> bool:
    """b is the very next word of the Quran after a (the next ayah's first included)."""
    if A.is_formula(a["key"]) or A.is_formula(b["key"]):
        return False
    if a["key"] == b["key"]:
        return b["modelWord"] == a["modelWord"] + 1
    return (_position(b["key"], 0) - _position(a["key"], 0) == 1000 and b["modelWord"] == 0
            and a["key"].split(":")[0] == b["key"].split(":")[0]
            and a["modelWord"] == len(PN.table()["ayahs"][a["key"]]) - 1)


def _quiet(env: np.ndarray, a: float, b: float) -> float:
    """Longest near-silence (s) inside a-b, against the voice around it."""
    i, j = max(0, int(a / T.HOP)), int(b / T.HOP) + 1
    near = env[max(0, i - 150):j + 150]
    if not len(near):
        return float("inf")
    longest = run = 0
    for low in env[i:j] < np.percentile(near, 90) - TRUST_QUIET_DB:
        run = run + 1 if low else 0
        longest = max(longest, run)
    return longest * T.HOP


def _room(run: list[dict], pace: float, env: np.ndarray) -> tuple[float, float]:
    """(time between run's two outer words over the time the inner words need, longest
    near-silence in it)."""
    since, until = run[0]["end"], run[-1]["start"]
    need = pace * sum(max(1, len(AP.word_form(w["key"], w["modelWord"]))) for w in run[1:-1])
    mid, half = (since + until) / 2, max((until - since) / 2, 0.15)
    return (until - since) / need, _quiet(env, mid - half, mid + half)


def _trusted(result: dict, path: list[dict], env: np.ndarray, findings: list[dict] = (),
             evidence=None) -> tuple[dict, list[dict]]:
    """Doubtful words of a certain passage shown from the Quran's own text: ({path index:
    receipt}, self-check findings settled the same way). Each sits in unbroken canonical
    order between two words heard on their own, with time and voice enough for it; never
    every word of an ayah (a skipped verse), nor a phrase the audio fits better without."""
    doubt = {w["pathIndex"] for w in result.get("unprovenWords", [])}
    doubt |= {i for i, w in enumerate(path) if not A.is_formula(w["key"])
              and (w["pace"] < AP.MIN_PACE or w["heardRequired"] is False
                   or w.get("absenceMargin", -99) >= AP.ABSENCE_MIN)}
    ayah = [i for i, w in enumerate(path) if not A.is_formula(w["key"])]
    solid = [i for i in ayah if i not in doubt and not path[i].get("cut")]
    if result.get("ambiguousWith") or len(solid) < max(TRUST_WORDS, TRUST_HEARD * len(ayah)):
        return {}, []
    size = lambda w: max(1, len(AP.word_form(w["key"], w["modelWord"])))
    pace = float(np.median([(path[i]["end"] - path[i]["start"]) / size(path[i]) for i in solid]))
    out = {}

    def between(solid, limit, beside=None):
        """Up to `limit` unclear words in a row between two heard ones (one of them in `beside`)."""
        for a, b in zip(solid, solid[1:]):
            run = path[a:b + 1]
            if beside is not None and not {a, b} & set(beside):
                continue
            if not 1 < b - a <= limit + 1 or not all(map(_follows, run, run[1:])):
                continue
            heard = {run[0]["key"], run[-1]["key"]}
            if any(w["key"] not in heard for w in run):
                continue
            # The audio fits better without one word of it: barely said, or a single dropped
            # word (accepted). Without two or more: a phrase was left out.
            if sum(w.get("absenceMargin", -99) >= AP.ABSENCE_MIN for w in run[1:-1]) > 1:
                continue
            room, quiet = _room(run, pace, env)
            if room < TRUST_ROOM or quiet > TRUST_QUIET:
                continue
            for i in range(a + 1, b):
                out[i] = {"key": path[i]["key"], "modelWord": path[i]["modelWord"], "start": path[i]["start"],
                          "end": path[i]["end"], "room": round(room, 2), "quiet": round(quiet, 2)}

    between(solid, TRUST_RUN)
    # Letters the free reading missed ("claimed-not-heard") inside words the path itself heard
    # or trusts: the same rule, over the words that own those letters.
    settled = []
    for f in findings:
        if f["kind"] != "claimed-not-heard" or not f.get("words"):
            continue
        since, until = min(w[2] for w in f["words"]), max(w[3] for w in f["words"])
        at = [i for i in ayah if path[i]["start"] < until and path[i]["end"] > since]
        if not at or len(at) > TRUST_RUN + 1 or at[0] == 0 or at[-1] == len(path) - 1:
            continue
        run = path[at[0] - 1:at[-1] + 2]
        if any(i in doubt and i not in out for i in range(at[0] - 1, at[-1] + 2)) \
                or not all(map(_follows, run, run[1:])) or any(w["key"] not in (run[0]["key"], run[-1]["key"]) for w in run):
            continue
        room, quiet = _room(run, pace, env)
        if room >= TRUST_ROOM and quiet <= TRUST_QUIET:
            settled.append(f)
    # At a repeat's turn and at the clip's ends no heard word stands on one side: the
    # second model and the letter model must place the word there themselves.
    if evidence and result.get("_second"):
        proven = turns.edges(result, path, solid, doubt, findings, settled, _follows, TRUST_RUN,
                             *evidence, RETRY_KEEP_TOLERANCE, result["_second"])
        if proven:       # a word proven there is a heard neighbour for one unclear word («ءاووا» in 8:72)
            between(sorted({*solid, *proven}), 1, proven)
            out.update(proven)
    return out, settled


def _skips(words: list[dict], gaps, removed=frozenset(), substitutions=frozenset()) -> list[str]:
    """Forward jumps between shown ayah words (canonical words never shown) with no
    reciter's mistake between them: unless the audio shows the reciter left them out,
    the engine missed them. A gap excuses a jump only when every canonical word it
    hides was proven replaced between these exact anchors or decoded inside that
    gap and left untitled (`removed`, (key, word, start, end))."""
    ayah = [w for w in words if not P.is_formula(w["key"])]
    out = []
    for x, y in zip(ayah, ayah[1:]):
        if x["key"].split(":")[0] != y["key"].split(":")[0]:
            continue
        px, py = _position(x["key"], x["word"]), _position(y["key"], y["word"])
        order = A.assets()[3]
        nxt = order[order.index(x["key"]) + 1] if order.index(x["key"]) + 1 < len(order) else None
        whole_next = y["key"] == nxt and y["word"] == 0 and x["word"] == len(P.verses()[x["key"]]["words"]) - 1
        if py <= px + 1 or whole_next:
            continue
        mx, my = (x["start"] + x["end"]) / 2, (y["start"] + y["end"]) / 2
        if any(g0 < my and g1 > mx for g0, g1 in (gaps or [])):
            length = {k: len(v["words"]) for k, v in P.verses().items()}
            hidden, k, n = [], x["key"], x["word"] + 1
            while (k, n) != (y["key"], y["word"]) and len(hidden) <= 60:
                if n >= length[k]:
                    k, n = order[order.index(k) + 1], 0
                    continue
                hidden.append((k, n))
                n += 1
            # removed inside this very gap, between x and y (a copy left untitled
            # elsewhere never excuses this jump: review 15 Dec, Astra)
            here = {(k, n) for k, n, a, b in removed if mx < (a + b) / 2 < my}
            if ((id(x), id(y)) in substitutions and x["key"] == y["key"]
                    and any(g0 <= x["end"] < y["start"] <= g1 for g0, g1 in gaps)):
                here.add((x["key"], x["word"]+1))  # only the proven replacement
            if hidden and all(h in here for h in hidden):
                continue
        out.append(f"{x['key']}:{x['word']} -> {y['key']}:{y['word']}")
    return out


def _retried(*args, **kw) -> dict:
    """A job that ran out of GPU memory says nothing about the clip: another program held the
    card. Free what this process caches, wait, and try again before holding."""
    for wait in (*GPU_WAITS, None):
        try:
            result = _job(*args, **kw)
        except Exception as e:      # whatever broke, the worker goes on: a fault, never a crash
            result = _crashed(args[0], args[1], e)
        if wait is None or "OutOfMemoryError" not in (result["job"].get("fault") or ""):
            return result
        try:
            import torch
            torch.cuda.empty_cache()
        except RuntimeError:        # a broken GPU context: only a new process helps
            return result
        time.sleep(wait)


def _crashed(path: Path, view: str, e: Exception) -> dict:
    at = traceback.extract_tb(e.__traceback__)
    where = f"{type(e).__name__} at {Path(at[-1].filename).name}:{at[-1].lineno}" if at else "its process"
    what = f"engine failed ({where}): {e}"[:300]
    return {"job": {"input": str(path), "sha256": None, "status": "hold", "fault": what, "engine": "v2", "view": view},
            "quality": {"status": "hold", "issues": [what], "notes": [], "cards": 0},
            "alignment": {"words": [], "cards": [], "gaps": None}, "_bundle": ("", {"verses": []})}


def _sweep() -> None:
    """Remove the private copies of videos that killed workers left behind."""
    for old in Path(tempfile.gettempdir()).glob("qp-*"):
        try:
            if re.fullmatch(r"qp-(engine|render)-[a-z0-9_]{8}", old.name) and time.time() - old.stat().st_mtime > STALE_S:
                shutil.rmtree(old, ignore_errors=True)
        except OSError:         # another worker removed it
            pass


_BUNDLE_FILES = {"subtitles.ass", "alignment.json", "metadata.json", "quality.json",
                 "job.json", ".previous-job.json", "render.json", "render.mp4"}


def _validate_folder(out: Path) -> set[str]:
    if out.is_symlink():
        raise ValueError(f"refusing a symlinked job directory: {out}")
    files = list(out.iterdir())
    if not files:
        return set()
    for f in files:
        # A hard-killed renderer can leave its staging files behind.
        part = re.fullmatch(r"\.render(?:\.part-(\d+)-\d+\.mp4|\.json\.(\d+))", f.name)
        stale = part and not Path(f"/proc/{part[1] or part[2]}").exists()
        if (f.name not in _BUNDLE_FILES and not stale) or f.is_symlink() or not f.is_file():
            raise ValueError(f"{out} holds other files")
    receipts = [f for f in files if f.name in ("job.json", ".previous-job.json")]
    job = json.loads(receipts[0].read_bytes()) if len(receipts) == 1 else None
    if not isinstance(job, dict) or job.get("engine") != "v2":
        raise ValueError(f"{out} is not a v2 job folder")
    return {f.name for f in files}


def _claim(path: Path, out: Path) -> None:
    if Path(path).resolve().is_relative_to(out.resolve()):
        raise ValueError(f"{out} contains the input")
    _validate_folder(out)
    # Retain proof of ownership after interruption without leaving a live approval.
    if (out / "job.json").exists():
        os.replace(out / "job.json", out / ".previous-job.json")
    (out / "render.json").unlink(missing_ok=True)


def run(path: Path, out: Path | None, view: str = DEFAULT_VIEW) -> dict:
    """In-process evaluation for the battery. Use run_limited for unattended work."""
    with exclusive(out):
        if out is not None:
            _claim(path, out)
        _sweep()
        with tempfile.TemporaryDirectory(prefix="qp-engine-") as pin:
            return _save(_evaluate(path, view, Path(pin)), out)


def _unclear_opening(result: dict) -> bool:
    """Only a weak first word over unexplained speech at the very start."""
    words, issues = result["alignment"]["words"], result["quality"]["issues"]
    return bool(any(s.startswith("unexplained speech: ['0.00-") for s in issues)
                and words and words[0].get("coverage", 1) <= .5 and words[0]["word"] > 0
                and not A.is_formula(words[0]["key"])
                and all(s.startswith(("unexplained speech:", "phonetic check: subtitle letters",
                                      "words not proven by the audio")) for s in issues))


def _confirmed_skip(words, issues, witness):
    """A single internal word freely heard by the other model on the source."""
    allowed = ("unexplained speech:", "canonical words skipped with no sign")
    if len(words) < TRUST_WORDS or not all(issue.startswith(allowed) for issue in issues):
        return None
    jumps = [(i, a, b) for i, (a, b) in enumerate(zip(words, words[1:]), 1)
             if a["key"] == b["key"] and b["word"] > a["word"] + 1]
    if len(jumps) != 1:
        return None
    i, a, b = jumps[0]
    if (A.is_formula(a["key"]) or b["word"] != a["word"] + 2
            or "modelWord" not in a or b.get("modelWord") != a["modelWord"] + 2
            or not .3 <= b["start"] - a["end"] <= 3
            or any(w["coverage"] != 1 or w["support"] != 1 for w in (a, b))):
        return None
    # At a stop the final tanwin can disappear. Require the entire remaining
    # consonant sequence inside this gap, allowing one adjacent phone at either edge.
    expected = "".join(AP.word_skeleton(a["key"], a["modelWord"] + 1)).removesuffix("ں")
    if len(expected) < 4:
        return None
    heard = AP.skeleton_of(foreign._heard(*witness(), a["end"], b["start"]))
    start = heard.find(expected)
    if start in (0, 1) and len(heard) - start - len(expected) <= 1:
        return i
    return None


def _same_occurrences(before, after):
    return len(before) == len(after) and all(
        (x["key"], x["word"]) == (y["key"], y["word"])
        and min(x["end"], y["end"]) > max(x["start"], y["start"])
        for x, y in zip(before, after))


def _restored_skip(original, retry, i):
    before, after = original["alignment"]["words"], retry["alignment"]["words"]
    if retry["alignment"].get("gaps") or len(after) != len(before) + 1:
        return False
    a, word, b = before[i - 1], after[i], before[i]
    return (word["key"] == a["key"] and word["word"] == a["word"] + 1
            and word["start"] >= a["end"] - .1 and word["end"] <= b["start"] + .1
            and word.get("absenceMargin", 0) <= -AP.ABSENCE_MIN and not word.get("cut")
            and _same_occurrences(before, after[:i] + after[i + 1:]))


def _restored_opening(original: dict, retry: dict) -> bool:
    """One preceding cut word. All other occurrences must still overlap in order."""
    before, after = original["alignment"]["words"], retry["alignment"]["words"]
    if (not before or len(after) != len(before) + 1 or retry["alignment"].get("gaps")
            or after[0].get("cut") != "head" or after[0]["coverage"] < .5
            or after[0]["key"] != before[0]["key"] or after[0]["word"] + 1 != before[0]["word"]):
        return False
    return _same_occurrences(before, after[1:])


OPENING = ("libopus", "96k", ".opus")
# The same recitation in two encodings nobody can tell apart passed in one and held in the other
# (4 of 6 real posts held on 23 Dec 2026): near a threshold the verdict hangs on the encoding.
HEARINGS = (("libopus", "64k", ".opus"), ("aac", "64k", ".m4a"))
HEARD_AGAIN_SIMILARITY = 0.5     # below it the clip is no recitation (engine_call.NOT_QURAN_SIMILARITY)


def _rendered(pinned: Path, codec: str, rate: str, ext: str) -> np.ndarray | None:
    """The same sound encoded again: a second acoustic view on the source clock. Never replaces the input."""
    target = pinned.with_name(f"{codec}{rate}{ext}")
    original = A.decode(pinned)
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(pinned),
                    "-ss", "0", "-vn", "-map", "0:a:0", "-fflags", "+bitexact", "-map_metadata", "-1",
                    "-ac", "2", "-ar", "48000", "-c:a", codec, "-b:a", rate, str(target)],
                   check=True, capture_output=True, timeout=A.DECODE_TIMEOUT)
    audio = A.decode(target)
    if 0 <= len(audio) - len(original) < 2400:        # an AAC file ends on a whole block
        audio = audio[:len(original)]
    # 64 kb/s kept 0.978 or more on 200 clips; one frame (40 ms) off falls far below
    if len(audio) != len(original) or not audio @ original > .95 * np.linalg.norm(audio) * np.linalg.norm(original):
        return None
    return audio


MISSING = ("words not proven", "words shown over near-silence", "words squeezed", "words the audio fits better without")
_REF = re.compile(r"(\d+:\d+):(\d+)")


def _filled_in(issues: list[str], again: dict) -> list[tuple[str, int]]:
    """Words the first hearing found missing that the second shows, but barely heard. A word cut
    out of a recitation came back that way in 12 of 236 test clips; one that was only blurred is
    heard clearly. The clip's own first and last word may be partial (user, Dec 2026)."""
    def refs(text):      # as named, and as displayed (8:6 «بَعْدَ مَا» is one word there, two in the model)
        named = {(k, int(n)) for k, n in _REF.findall(text)}
        maps = {k: PN.corpus_map(k) for k, _ in named if k in P.verses()}
        return named | {(k, m) for k, n in named if k in maps and n < len(maps[k]) for m in maps[k][n]}
    missing, (seq, at) = set(), _display_order()
    for issue in issues:
        if issue.startswith(MISSING) or "none of their required phonemes" in issue:
            missing |= refs(issue)
        elif issue.startswith("canonical words skipped"):
            jumps = [(k, int(n)) for k, n in _REF.findall(issue)]
            for x, y in zip(jumps[::2], jumps[1::2]):
                missing.update(seq[at[x] + 1:at[y]] if x in at and y in at else ())
    weak = refs(" ".join(n for n in again["quality"]["notes"]
                         if n.startswith(("shown from the Quran's text", "the main model's reading held"))))
    for w in ((again["alignment"].get("witness") or {}).get("secondReading") or {}).get("unheardByOthers", []):
        weak |= {(w["key"], n) for n in PN.corpus_map(w["key"])[w["modelWord"]]}
    if not any("posterior confidence" in issue for issue in issues):      # that one names no word
        weak &= missing
    return [(w["key"], w["word"]) for w in again["alignment"]["words"][1:-1] if (w["key"], w["word"]) in weak]


def _explained_away(issues: list[str], again: dict, letters, second) -> list[tuple[float, float]]:
    """Unexplained speech of the first hearing that the second shows as words neither other model
    reads there: three words of 12:3 before a clip came back as 40:18 (0.42 alike at best; the 17
    recitations rightly restored had 0.71 or more). Nor may both write a word there more often
    than it is shown: the second hearing can place its one copy on either."""
    out = []
    spans = [(float(a), float(b)) for issue in issues if issue.startswith("unexplained speech")
             for a, b in re.findall(r"([\d.]+)-([\d.]+) s", issue)]
    events, text = reentry._events(*second) if spans else [], lambda w: _shown_text(w["key"], w["word"]).replace(" ", "")
    recited = [w for w in again["alignment"]["words"] if not A.is_formula(w["key"])]
    for a, b in spans:
        within = [(w, min(b, w["end"]) - max(a, w["start"])) for w in recited]
        # long words may each reach only partly into it
        run = [w for w, s in within if s > (w["end"] - w["start"]) / 2] or [w for w, s in within if s > 0.1]
        if not run:
            continue
        since, until = run[0]["start"] - 0.1, run[-1]["end"] + 0.1

        ratio = lambda x, y: SequenceMatcher(None, x, y, autojunk=False).ratio()

        def alike(parts: list[str], heard: str) -> float:
            # Of a word the clip cuts, a rest may be all there is: heard itself, and beside the other words
            # («أَسْفَلَ» alone ends on what «سَـٰفِلِينَ» begins with, 95:5).
            shown, room = ["".join(parts)], len(heard) + 1 - sum(map(len, parts))
            if run[0].get("cut") == "head":
                rests = [parts[0][n:] for n in range(1, len(parts[0]) - 2)]
                shown += ["".join([r, *parts[1:]]) for r in rests if len(parts[0]) - len(r) >= -room and ratio(r, heard[:len(r)]) >= 0.75]
            if run[-1].get("cut") == "tail":
                rests = [parts[-1][:-n] for n in range(1, len(parts[-1]) - 2)]
                shown += ["".join([*parts[:-1], r]) for r in rests if len(parts[-1]) - len(r) >= -room and ratio(r, heard[-len(r):]) >= 0.75]
            return max(ratio(x, heard) for x in shown)
        sounds = [_consonants(_sounds(w["key"]).get(w["word"], ())) for w in run]
        known = max(alike([text(w) for w in run], "".join(h for h, s, e in letters if since < (s + e) / 2 < until)),
                    alike(sounds, _consonants([ch for t, ch, _ in events if since < t < until])))
        lo, hi = min(a, since), max(b, until)
        shown = [(text(w), w.get("cut")) for w in recited if w["end"] > lo and w["start"] < hi]
        # «وَمِنْ» holds a «مِنْ» too, and «أَسْلَمْتُ» cut at its end is «أَسْلِمْ» (2:131)
        copies = lambda x: sum(s.endswith(x) and len(s) <= len(x) + 1 or bool(cut) and x in s for s, cut in shown)
        written = [h for h, s, e in letters if lo < (s + e) / 2 < hi]
        more = any(min(written.count(text(w)), _whole_copies([(t, ch) for t, ch, _ in events if lo <= t < hi], {sound}, BREATH[0]))
                   > copies(text(w)) for w, sound in zip(run, sounds) if len(sound) > 1)
        if known < 0.7 or more:      # said twice and shown once is 0.67
            out.append((a, b))
    return out


def _heard_again(result: dict, path: Path, view: str, pin: Path) -> dict:
    """A held recitation, judged again from other renderings of the same sound. Each must pass every
    gate on its own, and hear clearly what the first hearing missed."""
    job, quality = result["job"], result["quality"]
    if not (TRUST and view == "phone" and PH.model_name() == "muaalem" and result["alignment"]["words"]
            and (job.get("reviewWordRun") or (quality.get("phonetic") or {}).get("similarity", 0) >= HEARD_AGAIN_SIMILARITY)):
        return result
    for codec, rate, ext in HEARINGS:
        try:
            audio = _rendered(pin / ("input" + path.suffix), codec, rate, ext)
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            job["fault"] = f"second hearing failed ({type(exc).__name__}): {exc}"[:300]
            return result
        if audio is None:
            continue
        retry = _readings(path, view, pin, alternate=audio)
        if retry["job"]["fault"] or retry["job"].get("degradedChecks"):
            job["fault"] = retry["job"]["fault"] or "; ".join(retry["job"]["degradedChecks"])[:300]
            return result
        passed = retry["job"]["status"] == "pass" and retry["job"]["sha256"] == job["sha256"] \
            and not _filled_in(quality["issues"], retry)
        if passed and any(issue.startswith("unexplained speech") for issue in quality["issues"]):
            try:
                own = A.decode(pin / ("input" + path.suffix))
                passed = not _explained_away(quality["issues"], retry, _letters(own, {}), PH.logprobs(own, PHONE_WITNESS))
            except (OSError, RuntimeError, subprocess.SubprocessError, ValueError) as exc:
                job["fault"] = f"second hearing failed ({type(exc).__name__}): {exc}"[:300]
                return result
        if passed:
            retry["quality"]["notes"] += [f"passed when heard again from a {codec} rendering of the same sound",
                                          "original audio held: " + "; ".join(quality["issues"])[:600]]
            return retry
        _retain_evidence(result, retry)
    quality["notes"].append("also held when heard again from other renderings")
    return result


@AP.reuse_searches()
def _evaluate(path: Path, view: str, pin: Path) -> dict:
    started = time.monotonic()
    result = _first_hearing(path, view, pin)
    if result["job"]["status"] == "hold" and not result["job"].get("fault"):
        result = _heard_again(result, path, view, pin)
    result["job"]["seconds"] = round(time.monotonic() - started, 2)
    return result


def _first_hearing(path: Path, view: str, pin: Path) -> dict:
    result = _readings(path, view, pin)
    delay = result.pop("_echo", None)
    skip = result.pop("_skip", None)
    if result["job"]["status"] != "hold" or result["job"].get("fault"):
        return result
    alternate = None
    if not delay:
        if not (TRUST and view == "phone" and PH.model_name() == "muaalem" and (skip or _unclear_opening(result))):
            return result
        pinned = pin / ("input" + path.suffix)
        try:
            alternate = echo.suppress_late(A.decode(pinned)) if skip else _rendered(pinned, *OPENING)
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            result["job"]["fault"] = f"recognition retry failed ({type(exc).__name__}): {exc}"[:300]
            return result
        if alternate is None:
            result["quality"]["notes"].append("normalized opening does not match the source timeline")
            return result
    # One bounded retry on the same snapshot. Keep a passing original untouched.
    retry = _readings(path, view, pin, delay, alternate=alternate)
    passed = retry["job"]["status"] == "pass" and retry["job"]["sha256"] == result["job"]["sha256"]
    if passed and not delay:
        passed = _restored_skip(result, retry, skip) if skip else _restored_opening(result, retry)
    if retry["job"]["fault"] or retry["job"].get("degradedChecks"):
        result["job"]["fault"] = retry["job"]["fault"] or "; ".join(retry["job"]["degradedChecks"])[:300]
    elif passed:
        if skip:
            retry["quality"]["notes"].append("single skipped word heard on source and restored after reducing late energy")
        elif alternate is not None:
            retry["quality"]["notes"].append("cut opening confirmed on an Opus reading with every later occurrence in place")
        retry["quality"]["notes"].append("original audio held: " + "; ".join(result["quality"]["issues"])[:600])
        result = retry
    else:
        result["quality"]["notes"].append("fixed echo retry also held" if delay
                                          else "retry did not confirm the missing word")
        _retain_evidence(result, retry)
    return result


def _retain_evidence(result, other):
    job, alt = result["job"], other["job"]
    if alt.get("reviewWordRun", 0) > job.get("reviewWordRun", 0) and alt["sha256"] == job["sha256"]:
        job["reviewWordRun"] = alt["reviewWordRun"]


def _readings(path: Path, view: str, pin: Path, delay=None, *, alternate: np.ndarray | None = None) -> dict:
    result = _retried(path, view, pin=pin, delay=delay, alternate=alternate)
    if TRUST and view == "phone" and PH.model_name() == "muaalem" and result["job"]["status"] == "hold" \
            and not result["job"].get("fault") and result["alignment"]["words"]:      # a fault is tried again whole
        again = _retried(path, view, second_reading=True, pin=pin, delay=delay, alternate=alternate)
        if again["job"]["status"] == "pass" and again["job"]["sha256"] == result["job"]["sha256"]:
            again["quality"]["notes"].append("the main model's reading held: " + "; ".join(result["quality"]["issues"])[:600])
            result = again
        elif again["job"].get("fault") and not result["job"].get("fault"):
            result["job"]["fault"] = again["job"]["fault"]      # the reading that could have passed it never ran
        elif again["job"]["status"] == "hold":
            _retain_evidence(result, again)
    return result


def _save(result: dict, out: Path | None) -> dict:
    ass, metadata = result.pop("_bundle")
    if out is not None:             # once, with the final verdict: nobody ever reads another one there
        try:
            _write_bundle(out, ass, result["alignment"], result["quality"], metadata, result["job"])
        except OSError as e:
            what = f"results could not be saved ({type(e).__name__}): {e}"[:300]
            result["job"].update(status="hold", fault=what)
            result["quality"].update(status="hold", issues=result["quality"]["issues"] + [what])
    return result


EDGE_WORD_S = 0.4        # s: a shorter piece of a word cut by the clip is not worth a title
EDGE_WORDS = 2           # at each end: beyond that the second model may be reciting from memory
EDGE_WORD_DB = 20.0      # dB below the clip's voice: softer is the last of a fade


def _found_too(words: list[dict], ref: dict) -> bool:
    """The second model, asked on its own, finds at least half of these words, each at the same
    time. Two calls to prayer whose words also stand in the Quran («لَا إِلَٰهَ إِلَّا») passed
    on the main model alone (16 Dec 2026)."""
    if ref.get("status") != "aligned":
        return False
    other = turns._shown(ref)
    # the letter model's words at a faded edge (_recover_edges) are that model's, and carry no modelWord
    ayah = [w for w in words if not P.is_formula(w["key"]) and "modelWord" in w]
    found = 0
    for w in ayah:
        if y := turns._same(w, other):
            found += 1
            other = [x for x in other if x is not y]      # one word bears out one word
    return 2 * found >= max(1, len(ayah))


def _edge_words(words: list[dict], ref: dict, env_db: np.ndarray, main=None) -> list[dict]:
    """Words right before the first shown word, or right after the last, that only the second
    model hears: the clip cuts or fades them (8:71 «ٱللَّهَ مِن», 63:2 «جُنَّةً»). Cut exactly
    between two words, 248 real clips gained no word nobody said; cut inside one, 27 regained it."""
    path = turns._shown(ref)
    voice = float(np.percentile(env_db, 90))
    loud = voice - EDGE_WORD_DB
    found = []
    for edge, step in ((words[0], -1), (words[-1], 1)):
        if "modelWord" not in edge:     # the letter model already added what it heard there
            continue
        i = next((i for i, y in enumerate(path) if y is turns._same(edge, path)), None)
        n = len(found) + EDGE_WORDS
        while i is not None and len(found) < n and 0 <= (i := i + step) < len(path):
            w = path[i]
            pair = (w, path[i + 1]) if step < 0 else (path[i - 1], w)
            # only its sound outside the words already shown counts
            a, b = (w["start"], min(w["end"], edge["start"])) if step < 0 else (max(w["start"], edge["end"]), w["end"])
            if (not _follows(*pair) or not w["coverage"] or not (w["deletionMargin"] or 0) > 0 or b - a < EDGE_WORD_S
                    or np.percentile(env_db[int(a / A.ENV_HOP):int(b / A.ENV_HOP) + 1], 90) < loud
                    # the main model hears another word there
                    or main and agree.other_word(AP.skeleton_of(foreign._heard(*main, a, b)), w, pair[step < 0])
                    # At an opening the next syllable can supply all the energy
                    # for an onset placed in silence. Allow genuinely faint attacks.
                    or step < 0 and env_db[int(a / A.ENV_HOP):int((a + AP.OWN_PAD) / A.ENV_HOP) + 1].max()
                    < voice - AP.INAUDIBLE_DB
                    # two model words spelling one display word («إِلْ يَاسِينَ»): it is on screen already
                    or w["key"] == edge["key"] and not A.is_formula(w["key"])
                    and edge["word"] in PN.corpus_map(w["key"])[w["modelWord"]]):
                break
            found.append({**w, "start": a, "end": b})
    out = AP.to_corpus_words(sorted(found, key=lambda w: w["start"]))
    for w in out:
        w["witness"] = PHONE_WITNESS
    return out


def _job(path: Path, view: str, second_reading: bool = False, *, pin: Path, delay=None, alternate: np.ndarray | None = None) -> dict:
    started = time.time()
    issues: list[str] = []
    notes: list[str] = []      # recorded findings that do not hold the clip
    faults: list[str] = []     # what the machine failed at: this hold is not the clip's

    def fault(what: str, e: Exception) -> str:
        faults.append(f"{what} ({type(e).__name__}): {e}"[:300])
        return faults[-1]
    # Gaps (GAPS): issues the owner's rule turns into untitled stretches, with the
    # shown words and time spans each one removes.
    excisable: set[str] = set()
    cut_words: list[dict] = []
    cut_spans: list[tuple[float, float]] = []
    substitutions = set()
    others = []          # speech that is not Quran

    def excise(issue: str, words=(), spans=()):
        issues.append(issue)
        excisable.add(issue)
        cut_words.extend(words)
        cut_spans.extend(spans)
    cards: list[P.Card] = []
    result, phonetic, frame, audio, duration = {"status": "not_run", "words": []}, None, None, None, 0.0
    ref = None           # independent reading, reused after checking a disputed span
    phone_path = None    # the decoder path, for the second phoneme witness
    phone_lp = None      # the main model's log-probabilities, to identify a stray
    digest, timeline = None, {}
    # Pin the input: probe, decode and hash one private copy, so the approved
    # subtitles and the recorded hash always describe the same bytes.
    pinned = Path(pin) / ("input" + path.suffix)
    try:
        if not pinned.exists():
            # A killed copier leaves only a partial file. All later attempts
            # and alternate readings use the same completed snapshot.
            partial = pin / "copy.part"
            shutil.copyfile(path, partial)
            os.replace(partial, pinned)
        digest = _sha256(pinned)
        timeline = A.media_timeline(pinned)
        if "audio" not in timeline:
            raise ValueError("the file has no audio stream")
        audio = A.decode(pinned)
        duration = len(audio) / 16000
    except ValueError as e:
        issues.append(str(e))
        audio = None
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as e:
        issues.append(f"audio could not be decoded ({type(e).__name__})")
        if not (isinstance(e, subprocess.CalledProcessError) and e.returncode > 0):    # ffmpeg refusing it, not killed
            fault("decoding", e)
        audio = None
    video = timeline.get("video")
    if audio is not None and video:
        lead = timeline["audio"]["start"] - video["start"] if "audio" in timeline else 0.0
        if late := _late_video(lead):
            issues.append(late)
        begin = min(video["start"], timeline["audio"]["start"])
        if video["duration"] is None or video["start"] + video["duration"] - begin < duration - 0.25:
            issues.append("the video stream ends before the audio: late subtitles would have no frames")
    # The decoder pads silence before audio that starts after the first video frame;
    # a declared length that ffprobe only estimated from the bitrate proves nothing.
    track = timeline.get("audio") or {}
    declared = None if track.get("estimated") else track.get("duration")
    if declared and video and track["start"] - video["start"] > 0.02:
        declared += track["start"] - video["start"]
    if audio is not None and declared and duration < min(declared, A.MAX_DECODE_SECONDS) - TRUNCATED_SECONDS:
        issues.append(f"only {duration:.2f} s of the declared {declared:.2f} s of audio decoded "
                      "(a truncated or damaged file)")
    box = timeline.get("container")
    if audio is not None and box and box["end"] < min(box["duration"], A.MAX_DECODE_SECONDS) - TRUNCATED_SECONDS:
        issues.append(f"the file's packets end at {box['end']:.2f} s of its declared {box['duration']:.2f} s "
                      "(a truncated or damaged file)")
    if audio is not None and duration < MIN_SECONDS:
        issues.append(f"audio is {duration:.2f} s, shorter than {MIN_SECONDS} s")
    elif audio is not None and duration > MAX_SECONDS:
        issues.append(f"audio is {duration:.0f} s, longer than the {MAX_SECONDS:.0f} s limit")
    elif audio is not None:
        original = audio
        if delay:
            audio = echo.remove(original, *delay)
            notes.append(f"fixed echo removed for recognition only ({delay[0]} samples at 16 kHz, gain {delay[1]})")
        elif alternate is not None:
            audio = alternate
        env_db = A.envelope(audio)
        try:
            if view == "phone":
                source = pinned if second_reading and not delay and alternate is None else None
                result, phonetic, frame = _phone_run(audio, duration, env_db, second_reading, source)
                phone_path = result.pop("_path", None)
                phone_lp = result.pop("_lp", None)
            else:
                result, phonetic, frame = _letter_run(audio, duration, env_db, view)
        except Exception as e:   # a model failure (non-finite output, CUDA, a missing checkpoint) is a recorded hold
            result = {"status": f"model_failed: {type(e).__name__}: {e}"[:300], "words": []}
            fault("main model", e)
        if view == "phone" and PH.model_name() != "muaalem":
            # qpw2v completes ayahs from memory (11 labelled false passes as the main model):
            # it may be run for diagnosis, never to approve a job.
            issues.append(f"the main phoneme model is {PH.model_name()}: only muaalem is validated to approve jobs")
        if result["status"] != "aligned" or not result["words"]:
            issues.append(f"no passage aligned ({result['status']})")
    witness_cache: dict = {}
    if not issues and view == "phone" and result["status"] == "aligned" and result["words"] \
            and result.get("unexplainedSpeech"):
        try:
            recovered = _recover_edges(audio, result, witness_cache)
        except (RuntimeError, OSError, ValueError) as e:   # a model failure is a hold, never a crash
            recovered, issues = [], issues + [fault("witness model failed", e)]
        if recovered:
            result.setdefault("witness", {})["edgeWords"] = recovered
    if not issues and result["status"] == "aligned" and result["words"]:
        repairs = result.pop("_repairs", [])
        others = [(a, b, why) for a, b, why, _ in repairs if why == foreign.TALK]
        for a, b, evidence, edge in repairs:
            excise(f"{evidence} at {a:.3f}-{b:.3f} s", spans=[(a, b)])
            if edge:
                substitutions.add(edge)
        repair_spans = tuple(cut_spans)
        if delay:
            # Inverse filtering can ring into digital padding. A late CTC
            # boundary must never extend speech past the last source sample.
            stop = (len(original) - int(np.argmax(original[::-1] != 0))) / 16000
            last = result["words"][-1]
            if last["start"] >= stop:
                issues.append("last word starts in digital silence after echo removal")
            elif last["end"] > stop + T.HOP:
                last["end"] = float(np.ceil(stop / T.HOP) * T.HOP)
                notes.append("bounded final word at the start of source silence")
        env, voice = T.speech_envelope(original), T.voicing(original)
        cards, run_issues = P.build_cards(result["words"], env, voice, duration)
        P.time_cards(cards, duration)
        issues += P.check(cards, duration, run_issues)
        trusted, settled = {}, []
        if TRUST and phone_path is not None:
            try:
                trusted, settled = _trusted(result, list(phone_path[2]), env, phonetic["findings"],
                                            (audio, phone_lp, frame))
            except (RuntimeError, OSError, ValueError) as e:   # a model failure is a hold, never a crash
                issues.append(fault("boundary model failed", e))
        if trusted:
            occs = list(phone_path[2])
            named = lambda flag: {f"{w['key']}:{w['modelWord']}" for i, w in enumerate(occs) if i not in trusted and flag(w)}
            result.setdefault("witness", {})["trusted"] = list(trusted.values())
            result["unprovenWords"] = [w for w in result.get("unprovenWords", []) if w["pathIndex"] not in trusted]
            # these findings name a word, not an occurrence: an untrusted copy keeps its name
            keep = named(lambda w: w["pace"] < AP.MIN_PACE)
            result["compressedWords"] = [x for x in result.get("compressedWords", []) if x in keep]
            keep = named(lambda w: w.get("absenceMargin", -99) >= AP.ABSENCE_MIN)
            result["absentWords"] = [x for x in result.get("absentWords", []) if x in keep]
            notes.append("shown from the Quran's text, barely heard: "
                         + ", ".join(f"{t['key']}:{t['modelWord']} at {t['start']} s" for t in trusted.values()))
        is_trusted = lambda w: any(t["key"] == w["key"] and t["modelWord"] == w["modelWord"]
                                   and t["start"] < w["end"] and t["end"] > w["start"] for t in trusted.values())
        unheard = [w for w in result["words"] if w.get("heardRequired") is False
                   and id(w) != result.get("_phantom") and not is_trusted(w)]
        if unheard:      # engine weakness: holds
            issues.append(f"{len(unheard)} words with none of their required phonemes heard: "
                          + ", ".join(f"{w['key']}:{w['word']}" for w in unheard[:5]))
        silent = _silent_words(result["words"], env_db)
        if silent and TRUST and phone_path is not None and not issues and not phonetic["findings"]:
            try:
                # Include any dip the single-word allowance already excused.
                dips = _silent_words(result["words"], env_db, include_soft=True)
                if _soft_words(dips, result, phone_path[2], phone_lp, frame, env_db, voice):
                    result.setdefault("witness", {})["softWords"] = dips
                    notes.append("quiet words confirmed by voiced peaks and three free readings")
                    silent = []
            except (RuntimeError, OSError, ValueError) as e:
                issues.append(fault("quiet word check", e))
        if silent:       # a cut: which word is gone is not certain (review 15 Dec): holds
            issues.append(f"words shown over near-silence ({PRESENCE_DB:.0f} dB below both neighbours; "
                          "a cut word the models filled in from context): "
                          + ", ".join(f"{w['key']}:{w['word']} at {w['start']} s" for w in silent[:5]))
        if view == "phone":
            order = {k: i for i, k in enumerate(A.assets()[3])}
            ayah_words = [w for w in result["words"] if not P.is_formula(w["key"])]
            # Reciters repeat the previous ayah from its start (75:31-32 and 96:17-18
            # said twice, confirmed by a blind listener); the decoder's repeat scope
            # allows exactly that jump. Any other return to an earlier ayah holds.
            length = {k: len(v["words"]) for k, v in P.verses().items()}
            back = [(x, y) for i, (x, y) in enumerate(zip(ayah_words, ayah_words[1:]))
                    if i + 1 not in result.get("_joins", ()) and order[y["key"]] < order[x["key"]]
                    and not _previous_ayah_restart(ayah_words, i, order, length)
                    and not _rerecited_restart(ayah_words, i, order, length)
                    and not _opening_preview(ayah_words, i, order, length)]
            detour = _detours(ayah_words) if GAPS else []
            # A detour that jumps ahead in the line (38:3: «كم أهلكنا» then «قبلهم من قرن»,
            # «من» left out, then said again whole) is the reciter's only when the audio
            # shows the skipped words unsaid; otherwise the decoder missed them: holds.
            def _proven(a, b):
                prev = ayah_words[a - 1]
                if _position(ayah_words[a]["key"], ayah_words[a]["word"]) <= _position(prev["key"], prev["word"]) + 1:
                    return True
                missing = _between(prev, ayah_words[a])
                if missing == []:
                    # Across an ayah boundary the numeric position jumps, even
                    # when there are no skipped words to test with _left_out.
                    return (not second_reading and phonetic["model"] != PHONE_WITNESS
                            and any(x is ayah_words[b] for x, _ in back)
                            and _interrupted_next_ayah(ayah_words, a, b, (phone_lp, frame), result["_witness"]))
                return missing is None or _left_out(phone_lp, frame, prev, ayah_words[a], env_db)
            try:
                detour = [(a, b) for a, b in detour if _proven(a, b)]
            except RuntimeError as e:    # no GPU memory: a hold that is tried again
                detour = []
                issues.append(fault("detour check failed", e))
            for a, b in detour:   # the reciter's mistake: left untitled
                said = ayah_words[a:b + 1]
                excise(f"reciter left the passage and came back: {said[0]['key']}:{said[0]['word']}-"
                       f"{said[-1]['key']}:{said[-1]['word']} at {said[0]['start']:.2f}-{said[-1]['end']:.2f} s", said)
            try:
                left = {id(w) for a, b in detour for w in ayah_words[a:b + 1]}
                other = _went_on([w for w in ayah_words if id(w) not in left], result["_witness"](),
                                 lambda: _letters(audio, witness_cache)) \
                    if not second_reading and phone_lp is not None and "_witness" in result else []
            except RuntimeError as e:
                other = []
                issues.append(fault("return check failed", e))
            if other:
                issues.append("a return the other models read as the ayah going on: " + ", ".join(
                    f"{x['key']}:{x['word']} -> {y['word']} at {y['start']:.2f} s" for x, y in other[:3]))
            try:
                # said up to a closing takbir it is no uncertain edge (112:2 again, then «ٱللَّهُ أَكْبَرُ»)
                lost = _lost_return(ayah_words, lambda: _letters(audio, {})) if ayah_words[-1:] == result["words"][-1:] else []
            except RuntimeError as e:
                lost = []
                issues.append(fault("return check failed", e))
            if lost:
                excise(f"a return nobody else hears as the clip ends: {lost[0]['key']}:{lost[0]['word']}-"
                       f"{lost[-1]['key']}:{lost[-1]['word']} at {lost[0]['start']:.2f}-{lost[-1]['end']:.2f} s", lost)
            try:
                worded = _worded_as_before(ayah_words, ((phone_lp, frame), result["_witness"]()), lambda: _letters(audio, {})) \
                    if GAPS and not second_reading and phone_lp is not None and "_witness" in result \
                    and _skips(ayah_words, None) else []
            except RuntimeError as e:
                worded = []
                issues.append(fault("slip check failed", e))
            for a, b in worded:
                x, y = ayah_words[a - 1], ayah_words[b + 1]
                excise(f"reciter said {x['key']}:{ayah_words[a]['word']}-{ayah_words[b]['word']} again for "
                       f"{x['key']}:{x['word'] + 1} at {x['end']:.2f}-{y['start']:.2f} s", ayah_words[a:b + 1], [(x["end"], y["start"])])
                substitutions.add((id(x), id(y)))
            inside = {id(w) for a, b in detour for w in ayah_words[a:b + 1]}
            inside |= {id(w) for w in lost}
            back = [(x, y) for x, y in back if id(x) not in inside and id(y) not in inside]
            if back:     # also how a misread or spliced stretch decodes (splice 8_3_pre): holds
                issues.append("restart into an earlier ayah (" + ", ".join(f"{x['key']} -> {y['key']}" for x, y in back[:3])
                              + "): only text already recited, said again up to where the reciter left it, is accepted")
        if result.get("unprovenWords"):
            second = {}     # qpw2v margin per unproven word (by identity), for the rasm agreement rule
            try:
                still, receipt = _witness(audio, result["unprovenWords"], witness_cache,
                                          path=list(phone_path[2]) if phone_path is not None else None)
            except (RuntimeError, OSError, ValueError) as e:
                still, receipt = result["unprovenWords"], {"error": fault("letter witness", e)}
            result["witness"] = {**result.get("witness", {}), **receipt}
            if still and phone_path is not None and PH.model_name() == PHONE_WITNESS:
                result["witness"]["phoneWitness"] = {"skipped": "the witness is the primary model"}
            elif still and phone_path is not None:
                try:
                    q, _ = result["_witness"]() if "_witness" in result else PH.logprobs(audio, PHONE_WITNESS)
                    margins = AP.second_margins(q, phone_path, still)
                    second = dict(zip(map(id, still), margins))
                    result["witness"]["phoneWitness"] = {
                        "model": PHONE_WITNESS, "device": PH.device(), "minMargin": PHONE_WITNESS_MIN_MARGIN,
                        "margins": [{"key": w["key"], "modelWord": w["modelWord"], "margin": round(m, 2)}
                                    for w, m in zip(still, margins)]}
                    still = [w for w, m in zip(still, margins) if not m >= PHONE_WITNESS_MIN_MARGIN]
                except Exception as e:   # any failure of the witness keeps the hold, recorded
                    result["witness"]["phoneWitness"] = {"error": fault("phone witness", e)}
            if still:
                try:
                    shown = list(phone_path[2]) if phone_path is not None else result.get("words", [])
                    still, result["witness"]["rasmWitness"] = RW.confirm(
                        audio, still, _uthmani_word, [second.get(id(w)) for w in still] if second else None,
                        shown=shown)
                except Exception as e:   # any failure of the witness keeps the hold, recorded
                    result["witness"]["rasmWitness"] = {"error": fault("rasm witness", e)}
            if still:    # engine weakness (mumbled, quiet): holds
                issues.append("words not proven by the audio (the phoneme model barely heard them and none of "
                              "the letter model, the second phoneme model or the rasm model heard them): "
                              + ", ".join(f"{w['key']}:{w['modelWord']}" for w in still[:5]))
        # Owner's decision (13 December 2026, 22:56 «فالذين» said «والذين», 24:36
        # «أن» heard «من»): a one-letter slip or mishear never holds the clip. The
        # canonical word is shown and the slip is recorded as a note.
        # More than one changed letter in a word is no slight slip: it holds.
        slips = result.get("recitationSlips") or []
        # one acoustic event judged for two skipped consonants counts once
        slips = list({(x["key"], x["modelWord"], x.get("copy", 0), x["start"]): x for x in slips}.values())
        bad = _slipped_words(result["words"], slips)
        if bad is None:
            issues.append("could not localize a multiple-letter slip to one occurrence")
        elif bad:
            excise("more than one letter heard differently in a word: " +
                   ", ".join(f"{w['key']}:{w['word']} at {w['start']} s" for w in bad), bad)
        for x in slips:
            notes.append(f"possible one-letter slip (shown as the canonical word): heard {x['heard']} for "
                         f"{x['canonical']} in {x['word']} ({x['key']}:{x['modelWord']}) at {x['start']} s")

        if result.get("compressedWords"):   # flags the cut's neighbour, not the cut word: holds
            issues.append("words squeezed below half a frame per phoneme (cut audio or a skipped word): "
                          + ", ".join(result["compressedWords"][:5]))
        # A skip or cut the decoder bridged, or a word the phoneme model cannot hear at all
        # (24:35 «نُورٍ» sung as a 2.5 s reverberant «nūūr»: Astra and Whisper hear it). The
        # two do not separate (loud unheard time inside the span overlaps cut clips, 15 Dec
        # 2026) and the letter witness also "hears" cut short words, so both hold: never shown as said.
        if result.get("restartSubstitutions"):   # never shown as said: holds in both modes
            issues.append("a restarted word the audio fits a neighbouring word better (cut copy or slip at a restart): "
                          + ", ".join(result["restartSubstitutions"][:5]))
        if result.get("absentWords"):
            issues.append("words the audio fits better without (skipped, cut, or not heard by the phoneme model): "
                          + ", ".join(result["absentWords"][:5]))
        if result.get("incompleteFormulas"):
            # A formula only partly said is left untitled; a formula beside an ayah word
            # missing its consonants, or out of its place, says the decoding around it is
            # unsure: holds (review 15 Dec, Astra: the damaged word would stay shown).
            whole = [f for f in result["incompleteFormulas"] if " (" not in f]
            placed = [f for f in result["incompleteFormulas"] if " (" in f]
            if whole:
                excise("formula not spoken whole: " + ", ".join(whole),
                       [w for w in result["words"] if w["key"] in set(whole)])
            if placed:
                issues.append("formula beside a damaged word or out of place: " + ", ".join(placed))
        if result.get("ambiguousWith"):
            issues.append("ambiguous ayah identity: the audio fits " + ", ".join(result["ambiguousWith"][:5])
                          + " equally well (same text, or an acoustic tie)")
        weak = [w for w in result["words"] if w.get("confidence", 1) < MIN_WORD_CONFIDENCE]
        if weak:         # engine weakness: holds
            issues.append(f"{len(weak)} words with posterior confidence < {MIN_WORD_CONFIDENCE}")
        def covered(f):
            return any(a <= f["start"] and f["end"] <= b for a, b in repair_spans)
        unplaced = _spans(result.get("unexplainedSpeech", [])) + \
            [(float(f["start"]), float(f["end"])) for f in phonetic["findings"]
             if f["kind"] == "heard-not-claimed" and not covered(f)]
        strays = {}
        try:
            strays = {sp: _stray(phone_lp, frame, env_db, sp, result["words"]) for sp in unplaced if GAPS}
        except RuntimeError as e:        # no GPU memory: a hold that is tried again
            issues.append(fault("stray check failed", e))
        for sp, where in strays.items():
            if where:    # the reciter's mistake: left untitled
                excise(f"reciter strayed at {sp[0]:.2f}-{sp[1]:.2f} s (reads {where}, not the passage's text)",
                       spans=[sp])
        if result.get("hiddenRepeats"):
            # A hidden repeat whose every word has a copy inside a stray is the decoder's
            # forced reading of that stray, which is left untitled; any other is the
            # engine's weakness (a repeat it could not place): holds.
            stray_spans = [sp for sp, where in strays.items() if where]
            # Findings name a word, not an occurrence: every copy must be inside a stray,
            # or a stray could excuse another copy's missed repeat (review 15 Dec).
            in_stray = lambda sp: any(a0 - 0.1 <= sp[0] and sp[1] <= a1 + 0.1 for a0, a1 in stray_spans)
            hidden = "a repeat may be hidden (a second copy of these words explains the audio better): " + \
                ", ".join(result["hiddenRepeats"][:5])
            own = result.get("hiddenRepeatSpans") or []
            if stray_spans and len(own) == len(result["hiddenRepeats"]) and all(in_stray(sp) for sp in own):
                excise(hidden + " (inside the reciter's stray)")
            elif (len(own) == len(result["hiddenRepeats"]) == 1 and "_letters" in result and "_witness" in result
                    and _slip_corrected(result, own[0], ((phone_lp, frame), result["_witness"]()), result["_letters"]())):
                notes.append("a word said one letter wrong and corrected at once is shown as the verse has it: "
                             + result["hiddenRepeats"][0])
            elif (len(own) == len(result["hiddenRepeats"]) == 1 and "_letters" in result and "_witness" in result
                    and _broken_off(result, own[0], ((phone_lp, frame), result["_witness"]()), result["_letters"]())):
                notes.append("the first, broken-off try at a word is left untitled: " + result["hiddenRepeats"][0])
            else:
                issues.append(hidden)
        if result.get("unexplainedSpeech"):
            rest = [x for x in result["unexplainedSpeech"] if not strays.get(_spans([x])[0])]
            if (rest and not issues and phone_path and not second_reading and not repairs and result.get("_confirmedSpan")
                    and _spans(rest) == [result["_confirmedSpan"]] and not phonetic["findings"]):
                try:
                    ref = AP.align_logprobs(*result["_witness"](), env_db)
                    if _same_speech({**result, "_path": phone_path}, ref, result["_confirmedSpan"]):
                        notes.append(f"speech at {rest[0]} confirmed in both centred windows and by the second model")
                        rest = []
                except (RuntimeError, OSError, ValueError) as e:
                    issues.append(fault("second model failed", e))
            if rest and not issues and phone_path and not second_reading and not repairs and "_witness" in result \
                    and not phonetic["findings"]:
                try:
                    q = result["_witness"]()
                    ref = AP.align_logprobs(*q, env_db)
                    if all(_drawn_out({**result, "_path": phone_path}, ref, sp, ((phone_lp, frame), q), lambda: _letters(audio, {}))
                           for sp in _spans(rest)):
                        notes.append(f"a vowel drawn out inside one word, heard whole by both models: {rest}")
                        rest = []
                except (RuntimeError, OSError, ValueError) as e:
                    issues.append(fault("second model failed", e))
            if rest:     # engine weakness, or unidentified speech: holds
                issues.append(f"unexplained speech: {rest}")
        for f in phonetic["findings"]:
            if f["kind"] == "heard-not-claimed":
                inside = any(where and a <= float(f["start"]) and float(f["end"]) <= b and _slip_within(result["words"], a, b)
                             for (a, b), where in strays.items())
                if not covered(f) and not inside and not strays.get((float(f["start"]), float(f["end"]))):
                    issues.append(f"phonetic check: speech at {f['start']}-{f['end']} s is not in the subtitles "
                                  f"(heard {f['heard']}, missed repeat or words)")
            elif f in settled:
                notes.append(f"shown from the Quran's text: letters {f['claimed']} near {f['at']} s were barely heard")
            else:        # engine weakness: holds
                issues.append(f"phonetic check: subtitle letters {f['claimed']} near {f['at']} s were not heard")
    if GAPS and view == "phone" and issues and all(i in excisable for i in issues):
        # Leave every unverified stretch untitled; show the rest if enough Quran remains.
        drop = {id(w) for w in cut_words}
        spans = _merge(cut_spans)
        # Any word touching an untitled stretch goes with it: its distinguishing
        # sound may come from the stray or splice (review 15 Dec, Astra).
        kept = [w for w in result["words"] if id(w) not in drop
                and not any(w["start"] < b and w["end"] > a for a, b in spans)]
        gaps = _merge(spans + [(w["start"], w["end"]) for w in result["words"] if not any(w is k for k in kept)])
        enough = lambda kept, gaps: _longest_run(kept, gaps) >= MIN_QURAN_RUN
        if not enough(kept, gaps):
            issues = [f"too little verified Quran to subtitle (longest run {_longest_run(kept, gaps)} words; "
                      f"{MIN_QURAN_RUN} needed) after leaving unverified stretches untitled"] + issues
        else:
            for _ in range(3):
                cards, run_issues = P.build_cards(kept, env, voice, duration, gaps=gaps)
                P.time_cards(cards, duration)
                again = P.check(cards, duration, run_issues)
                # A card a gap leaves too short to read is the stray's own lead-in or
                # trail («قُلْ» before a false start): it joins the gap.
                flash = [c for c in cards if c.end - c.start < P.MIN_VISIBLE
                         and any(g0 - 0.1 <= c.end <= g1 + 0.1 or g0 - 0.1 <= c.start <= g1 + 0.1 for g0, g1 in gaps)]
                if not flash:
                    break
                lost = [w for c in flash for w in c.words]
                kept = [w for w in kept if not any(w is x for x in lost)]
                gaps = _merge(gaps + [(w["start"], w["end"]) for w in lost])
            spoken = sum(w["end"] - w["start"] for w in kept if not P.is_formula(w["key"]))
            # Talk before or after a recitation is not the reciter's mistake: an edit may open
            # with a longer piece of a film (48:14).
            talk = [(a, b) for a, b, why in others if a <= 0 or b >= duration - 0.1] \
                if len({(w["key"], w["word"]) for w in kept if not P.is_formula(w["key"])}) >= TRUST_WORDS else []
            untitled = sum(b - a - sum(max(0.0, min(b, y) - max(a, x)) for x, y in talk) for a, b in gaps)
            if not enough(kept, gaps) or not cards or flash:
                issues = [f"too little verified Quran to subtitle (longest run {_longest_run(kept, gaps)} words; "
                          f"{MIN_QURAN_RUN} needed) after leaving unverified stretches untitled"] + issues
            elif untitled > MAX_GAP_SHARE * (untitled + spoken):
                issues = [f"untitled stretches ({untitled:.1f} s) outlast the verified recitation ({spoken:.1f} s): "
                          "not a recitation with mistakes"] + issues
            else:
                removed = frozenset((w["key"], w["word"], w["start"], w["end"]) for w in result["words"]
                                    if not any(w is k for k in kept) and not P.is_formula(w["key"]))
                notes += [f"left untitled: {i}" for i in issues]
                issues = list(again)
                result["words"], result["gaps"], result["_removed"] = kept, gaps, removed
                # The first reading was interrupted. A subsequent complete
                # reading of this ayah still gets its own marker.
                for c in cards:
                    if c.partial_head and any(a < c.speech_start and c.segment and b == c.segment[0]
                                              for a, b in repair_spans):
                        c.marker = False
    skipped = _skips(result.get("words", []), result.get("gaps"), result.pop("_removed", frozenset()), substitutions) \
        if result.get("status") == "aligned" else []
    if skipped:          # engine weakness unless a reciter's mistake explains it: holds
        issues.append("canonical words skipped with no sign the reciter left them out: " + ", ".join(skipped[:5]))
    if not issues and all(P.is_formula(w["key"]) for w in result["words"]):
        issues.append("no verse of the Quran: only a formula said around one")
    if not issues and view == "phone" and not second_reading and not result.get("_joins"):
        try:        # those two are read from both models already
            if ref is None:
                ref = AP.align_logprobs(*result["_witness"](), env_db)
            if not _found_too(result["words"], ref):
                issues.append("the second model does not find this passage: too little Quran to be sure of it")
            elif not result.get("gaps") and (more := _edge_words(result["words"], ref, env_db, (phone_lp, frame))):
                words = sorted(result["words"] + more, key=lambda w: w["start"])
                wider, run_issues = P.build_cards(words, env, voice, duration)
                P.time_cards(wider, duration)
                if not P.check(wider, duration, run_issues):      # else shown without them
                    result["words"], cards = words, wider
                    result.setdefault("witness", {})["edgeWords"] = more
                    notes.append("only the second model hears, at the clip's edge: "
                                 + ", ".join(f"{w['key']}:{w['word']}" for w in more))
        except (RuntimeError, OSError, ValueError) as e:   # a model failure is a hold, never a crash
            issues.append(fault("second model failed", e))
    notes += [n for c in cards for n in getattr(c, "quality_notes", [])]
    if view != "phone" and not issues:
        # comparison views lack the phone path's identity and occurrence gates
        issues.append(f"comparison view {view!r}: not eligible for approval")
    if faults and not issues:
        notes.extend(f"degraded check: {f}" for f in faults)
    status = "pass" if not issues else "hold"
    job = {"input": str(path), "sha256": digest, "status": status,
           "fault": "; ".join(faults) or None if status == "hold" else None,
           "degradedChecks": faults if status == "pass" else [],
           "engine": "v2", "view": view, "model": PH.model_id() if view == "phone" else view,
           "device": PH.device() if view == "phone" else _letter_device(view),
           "phoneticCheck": {k: v for k, v in (phonetic or {}).items() if k != "findings"} or None, "seconds": round(time.time() - started, 2), "duration": round(duration, 3)}
    alignment = {"region": result.get("region"), "score": result.get("score"), "frameSeconds": frame,
                 "recoveredBy": result.get("recoveredBy"), "gaps": result.get("gaps"), "witness": result.get("witness"),
                 "words": result.get("words", []), "cards": [{
                     "verseKey": c.key, "firstWord": c.first, "lastWord": c.last, "arabic": c.arabic,
                     "english": c.english, "start": round(c.start, 3), "end": round(c.end, 3),
                     "speechStart": round(c.speech_start, 3), "speechEnd": round(c.speech_end, 3),
                     "repeatOccurrence": c.repeat, "showAyahMarker": c.marker, "partialHead": c.partial_head,
                     "partialTail": c.partial_tail, "fadeOut": c.fade_out} for c in cards]}
    quality = {"status": status, "issues": issues, "notes": notes, "cards": len(cards),
               "checks": ["canonical coverage", "timing monotonic", "tails held", "line budgets", "english present",
                          "word confidence", "unexplained speech",
                          "phonetic self-check" if view == "phone" else "phonetic cross-check (muaalem)"],
               "phonetic": phonetic}
    metadata = {"verses": sorted({c.key for c in cards if not P.is_formula(c.key)},
                                 key=lambda k: tuple(map(int, k.split(":")))),
                "formulas": sorted({c.key.split(":")[1] for c in cards if P.is_formula(c.key)}),
                "style": P.style()["name"],
                "translation": " and ".join(P.TRANSLATION_NAMES[t] for t in sorted({c.translation for c in cards}))}
    if issues and not faults and result.get("_reviewRun", 0) >= MIN_QURAN_RUN:
        job["reviewWordRun"] = result["_reviewRun"]
    bundle = {"job": job, "quality": quality, "alignment": alignment, "_bundle": (P.to_ass(cards), metadata)}
    if (issues and not faults and not delay and alternate is None and not second_reading and view == "phone"
            and MIN_SECONDS <= duration <= MAX_SECONDS and PH.model_name() == "muaalem"):
        bundle["_echo"] = echo.estimate(audio)
        if (TRUST and not bundle["_echo"] and len(skipped) == 1 and not alignment["gaps"]
                and "_witness" in result and phonetic["model"] != PHONE_WITNESS):
            bundle["_skip"] = _confirmed_skip(alignment["words"], issues, result["_witness"])
    return bundle


def _write_bundle(out: Path, ass: str, alignment: dict, quality: dict, metadata: dict, job: dict) -> None:
    """Write all artifacts into a fresh directory, then swap it in, so a job
    directory never pairs an old approval with new subtitles. job.json records
    the subtitles' hash; the renderer refuses an ASS that does not match it."""
    previous_files = _validate_folder(out)
    out = out.resolve()
    tmp = Path(tempfile.mkdtemp(prefix=f".{out.name}.", dir=out.parent))
    try:
        (tmp / "subtitles.ass").write_text(ass, encoding="utf-8")
        job = {**job, "subtitlesSha256": hashlib.sha256(ass.encode()).hexdigest()}
        for name, data in (("alignment", alignment), ("quality", quality), ("metadata", metadata), ("job", job)):
            (tmp / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        old = None
        if out.exists():
            old = out.with_name(f".{out.name}.old-{os.getpid()}-{time.time_ns()}")
            os.replace(out, old)
        try:
            os.replace(tmp, out)
        except OSError:
            if old is not None:
                os.replace(old, out)          # put the previous bundle back
            raise
        if old is not None:
            # Leave any unexpected late arrivals intact.
            try:
                for name in previous_files:
                    (old / name).unlink(missing_ok=True)
                old.rmdir()
            except OSError:
                pass
    finally:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)


def _child(parent: int, response: Path, path: Path, pin: Path, view: str) -> None:
    os.setsid()
    ctypes.CDLL(None).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG
    if os.getppid() != parent:
        os._exit(1)
    result = _evaluate(path, view, pin)
    response.write_text(json.dumps(result), encoding="utf-8")


def _attempt(path: Path, pin: Path, view: str, attempt: int) -> dict:
    # Wait for the entire write and exit. A readable pipe only guarantees one
    # byte, and recv() can then block forever on a partially sent result.
    response = pin / f"result-{attempt}.json"
    fork = multiprocessing.get_context("fork")
    child = fork.Process(target=_child, args=(os.getpid(), response, path, pin, view))
    child.start()
    try:
        child.join(TIME_LIMIT)
        if child.exitcode is None:
            raise TimeoutError(f"no result after {TIME_LIMIT} s (the GPU or a file hung)")
        if child.exitcode:
            raise RuntimeError(f"the engine's process died (exit {child.exitcode})")
        result = json.loads(response.read_bytes())
        ass, metadata = result["_bundle"]
        if (not isinstance(ass, str) or not isinstance(metadata, dict)
                or not isinstance(result["alignment"], dict) or not isinstance(result["quality"], dict)
                or result["job"]["status"] not in ("pass", "hold")):
            raise ValueError("invalid worker result")
        return result
    finally:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            if child.is_alive():
                child.kill()
        child.join(10)
        if not child.is_alive():
            child.close()


def run_limited(path: Path, out: Path | None, view: str = DEFAULT_VIEW) -> dict:
    """Only the supervisor publishes, once a worker has finished successfully."""
    with exclusive(out):
        if out is not None:
            _claim(path, out)
        _sweep()
        with tempfile.TemporaryDirectory(prefix="qp-engine-") as pin:
            for n, wait in enumerate((*TRY_WAITS, None)):
                try:
                    result = _attempt(path, Path(pin), view, n)
                    if not result["job"]["fault"]:
                        break
                except (OSError, RuntimeError, ValueError, KeyError, TypeError) as e:
                    result = _crashed(path, view, e)
                if wait is not None:
                    time.sleep(wait)
            return _save(result, out)


def main() -> None:
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))     # ends the running try too
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--view", default=DEFAULT_VIEW)
    args = ap.parse_args()
    try:
        res = run_limited(args.input, args.out, args.view)
    except (OSError, ValueError) as e:
        # No write is safe when the folder is busy, mixed or inaccessible.
        res = _crashed(args.input, args.view, e)
    print(json.dumps({"status": res["job"]["status"], "fault": res["job"]["fault"], "issues": res["quality"]["issues"],
                      "cards": [(c["start"], c["end"], c["arabic"], c["english"]) for c in res["alignment"]["cards"]]},
                     ensure_ascii=False, indent=1))
    if res["job"]["fault"]:
        sys.exit(75)      # EX_TEMPFAIL: three tries failed; run the job again later


if __name__ == "__main__":
    main()
