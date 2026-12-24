"""Last retry for a long repeated word with inconsistent acoustic evidence.

The two alternate decodes are stability checks on one witness model. Require
separate evidence on the original clock from both the main and letter models.
"""

from itertools import groupby

import agree
import align as A
import align_phone as AP
import phonetic as PH
from reentry import _pos
from turns import BLOCK


def _runs(words):
    for k, items in groupby(enumerate(words), lambda x: _pos(x[1])):
        indices = [i for i, _ in items]
        if len(indices) >= 2:
            yield k, indices[0], indices[-1] + 1


def _clean(r, check=False):
    if r.get("status") != "aligned" or not r.get("_path") or r.get("cutWordsNotShown"):
        return False
    words = r["_path"][2]
    # Only the corroborating view can stop mid-word. Both the original
    # and proposed paths must have the full ending at its original time.
    if not words or any(
        A.is_formula(w["key"]) or w.get("cut") and not (check and w is words[-1] and w["cut"] == "tail")
        for w in words
    ):
        return False
    return not any(r.get(k) for k in BLOCK if k != "unexplainedSpeech")


def _suspect(r):
    if not _clean(r):
        return None
    ws = r["_path"][2]
    unplaced = [tuple(map(float, span.split()[0].split("-"))) for span in r.get("unexplainedSpeech", [])]
    found = []
    for key, i, j in _runs(ws):
        a, b = ws[i]["start"], ws[j - 1]["end"]
        boundary = (int(a // PH.WINDOW) + 1) * PH.WINDOW
        suspect = unplaced or any(w.get("repeatMargin", 0) > 0 for w in ws[i:j])
        if (
            0 < i
            and j < len(ws)
            and (suspect or a + PH.PAUSE < boundary < b - PH.PAUSE)
            and len(set(AP.word_skeleton(*key))) >= 3
            and all(a <= s and t <= b for s, t in unplaced)
        ):
            found.append((i, j))
    return found[0] if len(found) == 1 else None


def _view(audio, model, rate, tail, original):
    """Rate is in tenths of original speed. Keep the model's timestamps in source seconds."""
    from scipy.signal import resample_poly

    x = resample_poly(audio, 10, rate) if rate != 10 else audio
    lp, step = original if rate == 10 else PH.logprobs(x, model)
    dt = step * rate / 10
    if tail:
        # Move the seam out of the suspect word. Discard the first two
        # seconds of the new window, which have little preceding context.
        start = round((len(audio) / 16000 - tail) / dt)
        piece, _ = PH.logprobs(x[round(start * step * 16000) :], model)
        lead = round(2 / dt)
        lp = lp.copy()
        if len(piece) != len(lp) - start:
            raise ValueError("the new window does not cover the end of the recording")
        lp[start + lead :] = piece[lead:]
    return lp, dt


def _agree(base, target, check, span, tol):
    """Only the count of one adjacent word may change in the original reading."""
    i, j = span
    extra = len(target) - len(base)
    end = j + extra
    if extra <= 0 or end - i < 3 or len(target) != len(check) or abs(base[-1]["end"] - target[-1]["end"]) > tol:
        return None
    expected = base[:i] + [base[i]] * extra + base[i:]
    for n, (x, y, z) in enumerate(zip(expected, target, check)):
        if _pos(x) != _pos(y) or _pos(y) != _pos(z) or abs(y["start"] - z["start"]) > tol:
            return None
        if not i <= n < end and abs(x["start"] - y["start"]) > tol:
            return None
    if abs(base[i]["start"] - target[i]["start"]) > tol or abs(base[j - 1]["end"] - target[end - 1]["end"]) > tol:
        return None
    return range(i, end)


def _attacks(ws, other, run, ears, streams):
    """Every copy has to emit its own consonants and a fresh attack. A
    stretched vowel cannot be split by an improved forced score alone."""
    initial = AP.word_skeleton(*_pos(ws[run.start]))[0]
    evidence, starts = [], []
    for i in run:
        w, v = ws[i], other[i]
        a, b = w["start"], w["end"]
        if b - a < agree.LEFT_VOICED or abs(b - v["end"]) > PH.PAUSE:
            return False
        onsets = []
        for x, events in zip((w, v), streams):
            attacks = [(t, c) for t, c in events if x["start"] <= t < x["end"] and c in AP.CONSONANTS]
            if (
                x["coverage"] <= AP.WEAK_COVERAGE
                or x["deletionMargin"] < AP.MAX_REPEAT_MARGIN
                or agree._matched(x, [c for t, c in attacks])[0] < 2
            ):
                return False
            onsets.append(attacks[0][0])
        if abs(onsets[0] - onsets[1]) > PH.PAUSE or max(onsets) - a > agree.LEFT_VOICED:
            return False
        # Envelope refinement can move an attack back into the preceding
        # vowel. Keep that copy on screen up to the first agreed consonant.
        starts.append(round(max(a, min(onsets)), 3))
        if not agree._solid(w) or not ears.voiced(ws, i, i + 1, True):
            return False
        # Independent onset evidence, including a first consonant mistaken
        # for another in a noisy recording. At most one lacks a letter onset.
        letters = [h for h, t, _ in ears.letters if a <= t < min(b, a + agree.LEFT_VOICED)]
        if len(letters) > 1 or any(not h.startswith(initial) for h in letters):
            return False
        if not letters and not AP.skeleton_of(ears.free(a, min(b, a + agree.LEFT_VOICED))):
            return False
        evidence.append(bool(letters))
    return starts if sum(evidence) >= max(len(run) - 1, agree.MIN_HEARD * len(run)) else None


def _shared_opening(first, words, other, ears, tol):
    # The same opening word can occur just before this ayah as well. Match
    # the sound only if the complete opening pair is immediately repeated.
    x, y = first[0], words[0]
    return (
        len(words) >= 4
        and y["modelWord"] == 0
        and x["key"] != y["key"]
        and ears.follows(first[1], y)
        and not agree._solid(first[1])
        and AP.word_form(*_pos(x)) == AP.word_form(*_pos(y))
        and abs(x["start"] - y["start"]) <= tol
        and abs(x["end"] - y["end"]) <= tol
        and ears.follows(y, words[1])
        and list(map(_pos, words[:2])) == list(map(_pos, words[2:4]))
        and all(agree._solid(w) for w in words[:4] + other[:4])
        and all(
            AP.word_skeleton(*_pos(w)) and AP.word_skeleton(*_pos(w))[0] in ears.free(w["start"], w["end"])
            for w in words[:2]
        )
    )


def _hidden_pair(audio, first, pair, ears, model, letters, window, tol):
    """One stretched word in the main reading vs two in the second.
    Require a local preference for two in the main and a fresh decode
    with separate, matching letter and phoneme attacks on each copy."""
    x, y = pair
    a, b = x["start"], y["end"]
    key = _pos(x)
    if not any(
        _pos(w) == key
        and w.get("repeatMargin", 0) > AP.MAX_REPEAT_MARGIN
        and abs(w["start"] - a) <= tol
        and abs(w["end"] - b) <= tol
        for w in first
    ):
        return False
    if b - a > window - 4 or not ears.voiced(pair, 0, 2, True):
        return False
    start = max(0, min((a + b - window) / 2, len(audio) / 16000 - window))
    piece = audio[round(start * 16000) : round((start + window) * 16000)]
    lp, dt = PH.logprobs(piece, model)
    tokens = [(h, t + start) for h, t, _ in letters(piece) if a <= t + start < b]
    text = PH.skeleton(agree._row(*key)["text"])
    if len(tokens) != 2 or len(set(text)) < 3:
        return False
    for w, (h, t) in zip(pair, tokens):
        lo, hi = w["start"], w["end"]
        # Assign the local frame by its midpoint on the source clock.
        heard = agree._free(lp, dt, lo - start - dt / 2, hi - start - dt / 2)
        if (
            not lo <= t < min(hi, lo + agree.LEFT_VOICED)
            or not h.startswith(text[:2])
            or agree._matched(w, heard)[0] < 2
            or w["deletionMargin"] < AP.MIN_DELETION_MARGIN
            or not AP.skeleton_of(ears.free(lo, hi))
            or not AP.skeleton_of(heard).startswith(text[0])
        ):
            return False
    return True


def retry(audio, main, original, env, ears, model, longest, tol, letters, window, original_stream):
    span = _suspect(original)
    if span is None or not main.get("_path") or main.get("ambiguousWith"):
        return None
    base = original["_path"][2]
    duration = len(audio) / 16000
    tail = duration > PH.WINDOW + 2 and base[span[0]]["start"] > duration - PH.WINDOW + 2
    settings = [(9, PH.WINDOW), (10, PH.WINDOW + 2)] if tail else [(9, 0), (11, 0)]
    views = []
    for rate, tail_length in settings:
        lp, step = _view(audio, model, rate, tail_length, original_stream)
        r = AP.align_logprobs(lp, step, env)
        if tail and not views and not _clean(r) and _clean(r, check=True) and not r.get("unexplainedSpeech"):
            # A rate change can clip the last phoneme. That reading can
            # corroborate timing but must never supply the displayed tail.
            # Use the same shifted window at native speed for the proposal.
            native, dt = _view(audio, model, 10, tail_length, original_stream)
            proposed = AP.align_logprobs(native, dt, env)
            if not _clean(proposed) or proposed.get("unexplainedSpeech"):
                return None
            views = [(proposed, native, dt), (r, lp, step)]
            settings = [(10, tail_length), (rate, tail_length)]
            break
        if not _clean(r, check=bool(views)) or r.get("unexplainedSpeech"):
            return None
        views.append((r, lp, step))
    alt, lp, step = views[0]
    ws, other = [r["_path"][2] for r, _, _ in views]
    run = _agree(base, ws, other, span, tol)
    inv = AP._inverse()
    streams = [[(k * dt, inv[c]) for k, c in AP.greedy(q)] for _, q, dt in views]
    starts = run and _attacks(ws, other, run, ears, streams)
    if not starts:
        return None
    for i, onset in zip(run, starts):
        ws[i]["start"] = onset
    alt["words"] = AP.to_corpus_words(ws)
    confirmed = set(run)
    first = main["_path"][2]
    pairs = []
    for _, i, j in _runs(ws):
        if j - i == 2 and _hidden_pair(audio, first, ws[i:j], ears, model, letters, window, tol):
            confirmed.update((i, i + 1))
            pairs.append([ws[i]["start"], ws[i + 1]["start"]])
    shared = len(first) >= 2 and _shared_opening(first, ws, other, ears, tol)
    if shared:
        confirmed.update((0, 1))
    for i, (w, v) in enumerate(zip(ws, other)):
        if i in confirmed or not agree._solid(w) or not agree._solid(v):
            continue
        # A doubled letter in the free token can denote a geminate. Require
        # the same complete skeleton and the word's own independent onset.
        text = PH.skeleton(agree._row(*_pos(w))["text"])
        if (
            len(text) >= 3
            and text[0] in ears.free(w["start"], w["end"])
            and any(w["start"] <= (s + t) / 2 < w["end"] and PH.skeleton(h) == text for h, s, t in ears.letters)
        ):
            confirmed.add(i)
    result = agree.assess(main, alt, lp, step, ears, longest, confirmed, shared_opening=shared)
    if not result or "_phoneWords" in result:
        return None
    result["witness"]["repeatReading"] = dict(
        readings=[{"speed": rate / 10, "tailWindowSeconds": length} for rate, length in settings],
        originalCopies=span[1] - span[0],
        starts=starts,
        localPairs=pairs,
        sharedOpening=shared,
    )
    result["recoveredBy"] = "repeat confirmed across phoneme windows"
    return result, lp, step
