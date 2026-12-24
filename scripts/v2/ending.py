"""Recover a submerged ending only when open decodes place it independently.

A speed change may let the phone witness finish a phrase from memory. Two
speeds test timing stability, not truth. The additional words must also be
present, in order and in their own time, in free letter-model outputs.
"""

import numpy as np

import agree
import align as A
import align_phone as AP
import phonetic as PH
import phones as PN
import rasm_witness as RW
import turns


def _tokens(x, seconds, rate):
    """Greedy whole words on the original clock. No text or passage input."""
    from scipy.signal import resample_poly

    piece = x[-seconds * 16000:]
    offset = (len(x) - len(piece)) / 16000
    lp, _ = RW.logprobs(resample_poly(piece, 100, rate))
    out, word, prev = [], "", 0
    for i, c in enumerate(lp.argmax(1)):
        if c and c != prev:
            if c == RW.SEP:
                if word:
                    out.append((word, start, end))
                    word = ""
            else:
                end = offset + RW.frame_time(i) * rate / 100
                if not word:
                    start = end
                word += RW.LETTERS[c - 1]
        prev = c
    if word:
        out.append((word, start, end))
    return out


def _text(w):
    seq = RW.letters(PN.table()["ayahs"][w["key"]][w["modelWord"]]["text"])
    return "".join(RW.LETTERS[c - 1] for c in seq)


def _proof(words, streams, first_new, free, duration):
    """Require a continuous suffix with no extra tokens, even at the end.
    Only an interior word both original models placed can use one differing
    letter, which the primary phoneme stream must supply in that interval."""
    lines = []
    for tokens in streams:
        line = [t for t in tokens if t[2] >= words[0]["start"] - .1]
        if len(line) == len(words) and all(w["start"] - .15 <= a <= b <= (duration if w is words[-1] else w["end"] + .15)
                                         for w, (_, a, b) in zip(words, line)):
            lines.append(line)
    if len(lines) < 2:
        return None
    proof = []
    for i, w in enumerate(words):
        text = _text(w)
        hits = [(s, a, b) for line in lines for s, a, b in [line[i]] if s == text]
        if not hits:
            if i >= first_new or len(text) < 4 or w["deletionMargin"] < RW.AGREE_MARGIN:
                return None
            phones = AP.skeleton_of(free(w["start"], w["end"]))
            for line in lines:
                token = line[i]
                diff = [a for a, b in zip(text, token[0]) if a != b]
                if len(text) == len(token[0]) and len(diff) == 1 and diff[0] in phones:
                    hits.append(token)
        if not hits or (len(text) < 3 and i >= first_new and len(hits) < 2):
            return None
        s, a, b = hits[0]
        proof.append(dict(modelWord=w["modelWord"], read=s, heard=[round(a, 3), round(b, 3)], exact=s == text))
    return proof


def _stable(r):
    return (r.get("status") == "aligned" and r.get("_path") and
            not any(r.get(k) for k in (*turns.BLOCK, "recitationSlips", "cutWordsNotShown")))


def recover(audio, source, main, original, env, ears, longest, model):
    """Bounded last retry for a cut word with speech continuing behind it."""
    if not source or not main.get("unexplainedSpeech") or not _stable(original):
        return None
    body = main["_path"][2]
    n = len(body)
    if (n < agree.MIN_WORDS or body[-1].get("cut") != "tail"
            or not 1 <= len(audio) / 16000 - body[-1]["end"] <= 8
            or any(main.get(k) for k in (*turns.BLOCK, "recitationSlips", "cutWordsNotShown")
                   if k != "unexplainedSpeech")
            or any(A.is_formula(w["key"]) or w.get("cut") for w in body[:-1])
            or A.is_formula(body[-1]["key"])):
        return None
    prefix = [(i, i) for i in range(n)]
    other = original["_path"][2]
    if len(other) != n or sorted(agree._pairs(other, body)) != prefix or other[-1]["end"] <= body[-1]["end"] + 1:
        return None

    from scipy.signal import resample_poly

    def read(up, down):
        q, frame = PH.logprobs(resample_poly(audio, up, down), model)
        step = frame * down / up
        return AP.align_logprobs(q, step, env), q, step

    alt, q, step = read(5, 6)
    if not _stable(alt):
        return None
    words = alt["_path"][2]
    last = words[-1]
    if (not 1 <= len(words) - n <= 3 or sorted(agree._pairs(words, body)) != prefix
            or any(w.get("cut") or A.is_formula(w["key"]) for w in words)
            or last["modelWord"] + 1 != len(PN.table()["ayahs"][last["key"]])
            or not 0 <= len(audio) / 16000 - last["end"] <= 1):
        return None
    # Cover all of the original unexplained speech back to a clean anchor.
    onset = min(float(s.split("-")[0]) for s in main["unexplainedSpeech"])
    start = next((i for i, w in enumerate(words) if w["end"] >= onset), n)
    if (not 0 < start <= n - 2 or len(words) - start > 10 or not agree._heard(body[start])
            or any(w["key"] != last["key"] for w in words[start:])
            or not all(map(ears.follows, words[start:], words[start+1:]))
            or not ears.voiced(words, start, len(words), True)):
        return None
    check, _, _ = read(4, 5)
    if not _stable(check):
        return None
    same = check["_path"][2]
    if (len(same) != len(words) or sorted(agree._pairs(words, same)) != [(i, i) for i in range(len(words))]
            or any(b.get("cut") or max(abs(a[k] - b[k]) for k in ("start", "end")) > .25
                   or not a["heardRequired"] or not b["heardRequired"]
                   or max(a["deletionMargin"], b["deletionMargin"]) <= 0
                   for a, b in zip(words[n-1:], same[n-1:]))):
        return None
    stereo = A.decode(source, stereo=True)
    if len(stereo) != len(audio):
        return None
    streams = [_tokens(audio, 20, rate) for rate in (115, 130)]
    if not np.array_equal(stereo[:, 0], stereo[:, 1]):
        streams.extend(_tokens(side, 18, 115) for side in stereo.T)
    proof = _proof(words[start+1:], streams, n - start - 2, ears.free, len(audio) / 16000)
    if not proof:
        return None
    result = agree.assess(main, alt, q, step, ears, longest, confirmed=set(range(start+1, len(words))))
    if result:
        result["witness"]["endingLetters"] = dict(model=RW.MODEL_ID, device=RW.device(), words=proof)
        result["recoveredBy"] = "rate-stable ending with independent timed letters"
        return result, q, step
