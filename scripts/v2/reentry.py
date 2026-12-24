"""Positive evidence at a re-entry. All indices refer to this path, never to
every occurrence of a verse word. Returns candidate gaps, never display text."""
from __future__ import annotations

from functools import lru_cache
import numpy as np

import align as A
import align_phone as AP
import phones as PN
import phonetic as PH


def _events(lp, frame):
    inv = AP._inverse()
    return [(round(t * frame, 3), inv[i], float(np.exp(lp[t, i]))) for t, i in AP.greedy(lp)]


def _pos(w):
    return w["key"], w["modelWord"]


def _strong(w):
    return (not w.get("cut") and w["coverage"] == w["support"] == 1 and w["heardRequired"]
            and w["deletionMargin"] >= AP.MIN_DELETION_MARGIN and w["pace"] >= AP.MIN_PACE)


def preview(result, lp, frame, env, second, tolerance):
    """A weak opening jumps over a whole ayah. Try the body as the start
    region. An unrestricted second decode must independently pick that hook."""
    ws = result["words"]
    if not ws or not result.get("unprovenWords") or result.get("ambiguousWith") or A.is_formula(ws[0]["key"]):
        return None
    n = next((i for i, w in enumerate(ws) if w["key"] != ws[0]["key"]), len(ws))
    if n < 2 or n == len(ws) or ws[n]["word"] or A.is_formula(ws[n]["key"]):
        return None
    key, order = ws[n]["key"], A.assets()[3]
    if (order.index(key) <= order.index(ws[0]["key"]) + 1
            or result["unprovenWords"][0]["pathIndex"] >= n or result.get("unexplainedSpeech")):
        return None
    alt = AP.align_logprobs(lp, frame, env, params={"entry_ayah": key})
    if alt.get("status") != "aligned" or alt.get("ambiguousWith") or alt.get("unprovenWords"):
        return None
    head, body = alt["words"][:n], alt["words"][n:]
    if len(body) != len(ws)-n or alt["score"] < result["score"] - AP.REGION_MARGIN:
        return None
    if any(_pos(x) != _pos(y) or x["start"] != y["start"] or x["end"] != y["end"]
           or x.get("cut") != y.get("cut") for x, y in zip(body, ws[n:])):
        return None
    if any(w["key"] != key or w.get("cut") or w["word"] != head[0]["word"] + i for i, w in enumerate(head)):
        return None
    if not head[0]["word"] or not any([_pos(w) for w in body[i:i+n] if not w.get("cut")] == [_pos(w) for w in head]
                                     for i in range(len(body)-n+1)):
        return None
    q = second()
    independent = AP.align_logprobs(q, frame, env)
    if independent.get("status") != "aligned" or independent.get("ambiguousWith"):
        return None
    other = independent["words"][:n+1]
    if len(other) != n+1 or any(_pos(x) != _pos(y) or abs(x["start"]-y["start"]) > tolerance
                               or abs(x["end"]-y["end"]) > tolerance for x, y in zip(head+body[:1], other)):
        return None
    # Require all preview consonants in order in the union of free emissions,
    # including the clipped onset. A repeated copy later cannot contribute.
    events = sorted(_events(lp, frame) + _events(q, frame))
    for w in head:
        heard = iter(c for t, c, p in events if w["start"] <= t < w["end"] and p >= AP.HEARD)
        if not all(c in heard for c in AP.word_skeleton(*_pos(w))):
            return None
    alt["recoveredBy"] = "opening re-entry confirmed by unrestricted second decode"
    return alt


def _short_double(result, i, lp, frame, env, second, penalty):
    """A short connected word can restart in the next word's onset (e.g. في الـ).
    Require two distinct consonant + vowel attacks in BOTH free decodings and
    matching, independently realigned copies. Never divide a long vowel."""
    old = result["words"]
    target = _pos(old[i])
    form = AP.word_form(*target)
    if (not 0 < i < len(old) - 1 or len(form) != 2 or form[0] not in AP.CONSONANTS
            or form[1] in AP.CONSONANTS or old[i].get("cut")
            or _pos(old[i+1]) != (target[0], target[1]+1)):
        return None
    expected = [_pos(w) for w in old]
    expected.insert(i, target)
    readings = []
    for stream, cost in ((lp, penalty / 2), (second(), penalty)):
        alt = AP.align_logprobs(stream, frame, env, {"P_REPEAT": cost})
        if (alt.get("status") != "aligned" or any(alt.get(k) for k in
                ("hiddenRepeats", "unexplainedSpeech", "unprovenWords", "ambiguousWith",
                 "absentWords", "compressedWords", "restartSubstitutions", "cutWordsNotShown"))
                or list(map(_pos, alt["words"])) != expected):
            return None
        ws = alt["_path"][2]
        if list(map(_pos, ws)) != expected:
            return None
        pair = ws[i:i+2]
        events = _events(stream, frame)
        for w in pair:
            phones = tuple(c for t,c,p in events if w["start"] <= t < w["end"] and p >= AP.HEARD)
            if (phones != form or w["coverage"] != 1 or w.get("cut")
                    or not w["deletionMargin"] > AP.MAX_REPEAT_MARGIN):
                return None
        if pair[1]["start"] - pair[0]["start"] < 0.3 or pair[0]["end"] > pair[1]["start"]:
            return None
        readings.append(alt)
    main, other = readings
    ws = main["words"]
    if any(abs(x[k] - y[k]) > 4 * frame for x,y in zip(ws[i:i+2], other["words"][i:i+2])
           for k in ("start", "end")):
        return None
    # Only the onset of the following word can move to make room for the second copy.
    for j, w in enumerate(old):
        kept = ws[j + (j > i)]
        if (kept["end"] != w["end"] or kept.get("cut") != w.get("cut")
                or (j != i+1 and kept["start"] != w["start"])):
            return None
    if not old[i+1]["start"] <= ws[i+2]["start"] <= old[i+1]["start"] + 0.3 + 1e-6:
        return None
    main["recoveredBy"] = "short repeat confirmed by both phoneme models"
    return main


def double(result, lp, frame, env, second, penalty):
    """Propose exactly one additional complete adjacent copy. Independent
    acoustic support is required separately in each half of the old span."""
    if len(result.get("hiddenRepeatSpans", [])) != 1 or any(result.get(k) for k in
            ("ambiguousWith", "unexplainedSpeech", "unprovenWords", "absentWords", "compressedWords", "restartSubstitutions")):
        return None
    a, b = result["hiddenRepeatSpans"][0]
    old = result["words"]
    i = next((i for i,w in enumerate(old) if w["start"] <= a < w["end"] == b), None)
    if i is None or A.is_formula(old[i]["key"]):
        return None
    if len(AP.word_skeleton(*_pos(old[i]))) == 1:
        return _short_double(result, i, lp, frame, env, second, penalty)
    alt = AP.align_logprobs(lp, frame, env, {"P_REPEAT": penalty})
    if (alt.get("region") != result["region"] or any(alt.get(k) for k in
            ("hiddenRepeats", "unexplainedSpeech", "unprovenWords", "ambiguousWith"))):
        return None
    ws = alt["words"]
    signature = lambda seq: [(_pos(w), w["start"], w["end"], w.get("cut")) for w in seq]
    if signature(ws[:i]+ws[i+2:]) != signature(old[:i]+old[i+1:]) or len(ws) != len(old)+1:
        return None
    pair = ws[i:i+2]
    if pair[0]["start"] != old[i]["start"] or pair[1]["end"] != b:
        return None
    want = "".join(AP.word_skeleton(*_pos(old[i])))
    if len(set(want)) < 2:
        return None
    main, witness = _events(lp, frame), _events(second(), frame)
    if any(w["support"] != 1 for w in pair):
        # One of its letters sounds like its neighbour to the main model («وَعَنْ وَعَنْ», 7:17:
        # the second ع as ء): then the second model must place both copies there, every sound heard.
        ref = AP.align_logprobs(second(), frame, env)
        there = [y for y in ref.get("words", []) if _pos(y) == _pos(old[i]) and y["start"] < b and y["end"] > pair[0]["start"]]
        if ref.get("status") != "aligned" or len(there) != 2 or any(
                y.get("cut") or y["support"] != 1 or y["coverage"] != 1
                or any(abs(w[k] - y[k]) > 4 * frame + 1e-6 for k in ("start", "end")) for w, y in zip(pair, there)):
            return None
    for w in pair:
        if _pos(w) != _pos(old[i]) or w.get("cut"):
            return None
        def heard(stream):
            return AP.skeleton_of("".join(c for t,c,p in stream if w["start"] <= t < w["end"] and p >= AP.HEARD))
        own = heard(main)
        if (heard(witness) != want or len(own) != len(want)
                or sum(c != d for c,d in zip(own,want)) > 1 or own[0] != want[0] or own[-1] != want[-1]):
            return None
    alt["recoveredBy"] = "two separately anchored copies"
    return alt


def _corrected(path, i, j):
    """An uninterrupted later reading of the left anchor, the disputed word
    and the right anchor. Never use a copy as evidence for the disputed slot."""
    key, a = _pos(path[i])
    return next((k for k in range(j+1, len(path)-2)
                 if all(_pos(path[k+d]) == (key, a+d) and _strong(path[k+d])
                        for d in range(3))), None)


@lru_cache(None)
def _forms():
    forms = {}
    for rows in PN.table()["ayahs"].values():
        for r in rows:
            forms.setdefault(A.norm(r["text"]), set()).add("".join(PN._collapse(r["wasl"])))
    return forms


def _replacement(x, y, events, letters):
    """Both free decodes must delimit the same complete noncanonical word.
    Do not borrow the next word's onset or a shared consonant."""
    key, a = _pos(x)
    missing = AP.word_skeleton(key, a+1)
    left, right = AP.word_skeleton(*_pos(x)), AP.word_skeleton(*_pos(y))
    if not left or not right or not missing:
        return None
    forms, onsets = [], []
    for stream in events:
        mid = [(t, c, p) for t, c, p in stream if x["end"] <= t < y["end"]]
        k = next((j for j, (_, c, _) in enumerate(mid) if c == right[0]), None)
        if not k or mid[k][2] < AP.SLIP_OTHER_MIN:
            return None
        extra = mid[:k]
        form = "".join(PN._collapse("".join(c for _, c, _ in extra)))
        if (len(form) < 2 or min(p for _, _, p in extra) < AP.HEARD
                or not any(c in AP.CONSONANTS and c not in (*missing, left[-1], right[0])
                           and p >= AP.SLIP_OTHER_MIN and t < y["start"] for t, c, p in extra)):
            return None
        forms.append(form)
        onsets.append(mid[k][0])
    end = min(onsets)
    heard = [h for h, a0, b in letters() if x["end"] <= a0 and b < end]
    if (len(heard) == 1 and forms[0] == forms[1] and forms[0] in _forms().get(heard[0], ())
            and heard[0] != A.norm(PN.table()["ayahs"][key][a+1]["text"])
            and max(onsets)-end <= AP.OWN_PAD and y["start"] <= end):
        return end, heard[0]
    return None


def _changed_ending(y, events, start):
    """A substitution can govern a different case vowel on its complement."""
    form = AP.word_form(*_pos(y))
    if not form or form[-1] not in "َُِ":
        return False
    heard = []
    for stream in events:
        phones = [(c,p) for t,c,p in stream if start <= t <= y["end"]]
        if not phones:
            return False
        actual = tuple(PN._collapse("".join(c for c,p in phones)))
        if (actual[:-1] != form[:-1] or actual[-1] not in "َُِ" or actual[-1] == form[-1]
                or phones[-1][1] < AP.SLIP_OTHER_MIN):
            return False
        heard.append(actual[-1])
    return heard[0] == heard[1]


def _opening_correction(path, main):
    """An immediately repeated opening with one explicit internal vowel
    correction. Compare against stop as well as connected pronunciation."""
    x, y = path[:2]
    if _pos(x) != _pos(y) or not _strong(x) or not _strong(y):
        return False
    row = PN.table()["ayahs"][x["key"]][x["modelWord"]]
    def phones(w):
        return [(c, p) for t,c,p in main if w["start"] <= t < w["end"]]
    first, second = phones(x), phones(y)
    if "".join(c for c,p in second) != row["start"]:
        return False
    if "".join(c for c,p in first) in (row["start"], row["wasl"]) or len(first) != len(row["stop"]):
        return False
    diff = [(c,p,d) for (c,p),d in zip(first,row["stop"]) if c != d]
    return len(diff) == 1 and all(c in "َُِ" and d in "َُِ" and p >= AP.SLIP_OTHER_MIN for c,p,d in diff)


def _restart(path, i, events, letters, max_seconds):
    """Between a broken run and its replay, find consonants incompatible
    with both a continuation and an extra copy of either boundary word."""
    x, y = path[i:i+2]
    key, a = _pos(x)
    b = y["modelWord"]
    n = i+1 + a-b
    if (key != y["key"] or b > a or n+1 >= len(path) or not _strong(y)
            or y["start"]-x["end"] > max_seconds or x["coverage"] < AP.WEAK_COVERAGE):
        return None
    if not all(_pos(path[k]) == (key, b+k-i-1) and _strong(path[k]) for k in range(i+1, n+2)):
        return None
    next_word = "".join(AP.word_skeleton(key, a+1))
    edges = ["".join(AP.word_skeleton(key, j)) for j in (a, b)]
    if not next_word or not all(edges):
        return None
    streams = []
    for stream in events:
        cs = [(t, c, p) for t, c, p in stream if x["end"] <= t < y["end"] and c in AP.CONSONANTS]
        # End precisely at the restart consonant, not the possibly earlier
        # energy-refined display onset. Never take evidence from that word.
        j = next((k for k, (t, c, p) in enumerate(cs)
                  if t >= y["start"]-AP.OWN_PAD and c == edges[1][0]), None)
        if not j:
            return None
        sound = AP.skeleton_of("".join(c for _, c, _ in cs[:j]))
        if (not sound or next_word.startswith(sound) or sound.startswith(next_word)
                or any(edge in sound or sound in edge for edge in edges)):
            return None
        streams.append((cs[j][0], cs[:j], sound))
    (t, h, first), (u, k, other) = streams
    # Require a shared onset, and two distinct high-confidence consonants
    # in lockstep, at least one incompatible with the expected continuation.
    shared = {c for a0, c, p in h for b0, d, q in k if c == d and abs(a0-b0) <= AP.OWN_PAD+1e-6
              and min(p, q) >= AP.SLIP_OTHER_MIN}
    if (first[:2] != other[:2] or len(shared) < 2 or not shared.difference(next_word)
            or abs(t-u) > AP.OWN_PAD+1e-6):
        return None
    end = max(y["start"], min(t, u))
    transcript = "".join(w for w, a0, b0 in letters() if x["end"] <= a0 and b0 < end)
    if not PH.skeleton(transcript).startswith(first[:2]):
        return None
    return x["end"], end, first


AHEAD_WORDS = 6      # words skipped, and words said before going back, that still read as a slip


def _ahead(path, i, events, letters, max_seconds):
    """The reciter skipped words of the ayah, noticed and went back (19:33: «يَوْمَ أَمُوتُ»,
    then «يَوْمَ وُلِدتُّ وَيَوْمَ أَمُوتُ»). What was said before going back must be, in both
    models and the letter model, exactly words that come later in this ayah, and the new start
    must read on without a break through all of them."""
    x, y = path[i:i+2]
    key, a = _pos(x)
    b = y["modelWord"]
    if key != y["key"] or b > a or y["start"] - x["end"] > max_seconds or not _strong(x):
        return None
    sounds = set()
    for stream in events:
        heard = AP.skeleton_of("".join(c for t, c, p in stream if x["end"] <= t < y["start"] - AP.OWN_PAD and p >= AP.HEARD))
        sounds.add(heard)
    if len(sounds) != 1 or len(sound := sounds.pop()) < 3:
        return None
    rows = PN.table()["ayahs"][key]
    said = [h for h, t, u in letters() if x["end"] <= (t + u) / 2 < y["start"]]
    for c in range(a + 2, min(a + 2 + AHEAD_WORDS, len(rows))):
        d = c + len(said)
        if (0 < len(said) <= AHEAD_WORDS and d <= len(rows) and said != [A.norm(w["text"]) for w in rows[a+1:a+1+len(said)]]
                and said == [A.norm(w["text"]) for w in rows[c:d]]
                and sound == AP.skeleton_of("".join(w["wasl"] for w in rows[c:d]))):
            again = path[i+1:i+1 + d-b]
            if list(map(_pos, again)) == [(key, n) for n in range(b, d)] and all(map(_strong, again)):
                return x["end"], y["start"], sound
    return None


def _omission(path, i, k, events, lp, q, frame, left_out):
    """A forced phantom, then an audibly abandoned retry, then a correct
    replay. Mere deletion, even with another complete copy, is insufficient."""
    x, m, y = path[i:i+3]
    key, a = _pos(x)
    if (_pos(m) != (key, a+1) or m["heardRequired"] or m["support"] or m["pace"] >= AP.MIN_PACE
            or not x["end"] <= m["start"] < m["end"] <= y["start"]
            or not m.get("absenceMargin", 0) >= AP.ABSENCE_MIN or not left_out(x, y)):
        return None
    if not AP.absence_margin(q, frame, x, [_pos(m)], y) >= AP.ABSENCE_MIN:
        return None
    # Positive direct transition: both free readings must make the same
    # consonant junction, with no other phones claimed as consonants there.
    left = AP.word_skeleton(*_pos(x))
    if not left:
        return None
    for stream in events:
        cs = [(t,c,p) for t,c,p in stream if x["start"] <= t < y["end"] and c in AP.CONSONANTS]
        before = [c for t,c,p in cs if t < x["end"] and p >= AP.SLIP_OTHER_MIN]
        after = [c for t,c,p in cs if t >= x["end"]]
        if (not before or before[-1] != left[-1]
                or tuple(PN._collapse("".join(after))) != AP.word_skeleton(*_pos(y))):
            return None
    # The interrupted start must itself be heard twice, with a distinct
    # incomplete prefix of its successor before the second onset.
    j = next((j for j in range(i+3, k) if _pos(path[j]) == _pos(path[j+1])), None)
    if j is None:
        return None
    z, retry = path[j:j+2]
    b = z["modelWord"]
    if (z["key"] != key or b > a or not _strong(z) or not _strong(retry)
            or not all(_pos(path[u]) == (key, a+u-i) for u in range(i+2, j))
            or not all(_pos(path[u]) == (key, b+u-j-1) and _strong(path[u]) for u in range(j+1, k+1))):
        return None
    start = "".join(AP.word_skeleton(key, b))
    following = "".join(AP.word_skeleton(key, b+1))
    def skel(lo, hi):
        return AP.skeleton_of("".join(c for t, c, p in events[0] if lo <= t < hi and p >= AP.SLIP_OTHER_MIN))
    if not start or skel(z["start"], z["end"]) != start:
        return None
    onset = next((t for t, c, p in events[0] if retry["start"] <= t < retry["end"]
                  and c == start[0] and p >= AP.SLIP_OTHER_MIN), None)
    if onset is None or skel(onset, retry["end"]) != start:
        return None
    part = skel(z["end"], onset)
    if len(set(part)) < 2 or not following.startswith(part) or part == following:
        return None
    # Recheck the right neighbour on the corrected adjacency. Its original
    # three-word score forced the phantom into the same window.
    if i+3 >= j or not all(_strong(w) for w in path[i+3:j]):
        return None
    for mat in (lp, q):
        if not AP.absence_margin(mat, frame, x, [_pos(y)], path[i+3]) <= -AP.MIN_DELETION_MARGIN:
            return None
    return j, onset, part


def resolve(r, lp, frame, second, letters, left_out, max_seconds):
    """Only resolve a dispute if display and path indices agree exactly.
    Changes are local to this clip. The engine reruns the ordinary gap gates."""
    states, lat, path, _ = r["_path"]
    words = r["words"]
    if (r.get("ambiguousWith") or r.get("restartSubstitutions") or len(path) != len(words)
            or any(A.is_formula(w["key"]) or _pos(w) != _pos(x) or w["word"] != x["modelWord"]
                   or w.get("cut") for w, x in zip(words, path))):
        return []
    @lru_cache(None)
    def events():
        return _events(lp, frame), _events(second(), frame)

    letters = lru_cache(None)(letters)
    gaps = []
    def delay(i, t):
        words[i]["start"] = path[i]["start"] = t

    for i, x in enumerate(path[:-1]):
        key, a = _pos(x)
        if not _strong(x):
            continue
        for j in range(i+1, min(i+3, len(path))):
            y = path[j]
            if _pos(y) != (key, a+2) or not _strong(y) or (j == i+2 and path[i+1]["heardRequired"]):
                continue
            k = _corrected(path, i, j)
            if k is None:
                continue
            if j == i+1 and y["start"] > x["end"] and y["start"]-x["end"] <= max_seconds:
                sub = _replacement(x, y, events(), letters)
                if sub:
                    end, heard = sub
                    if _changed_ending(y, events(), end):
                        j += 1
                        if j >= len(path) or _pos(path[j]) != (key, a+3) or not _strong(path[j]):
                            continue
                        heard += " + changed case ending"
                        end = path[j]["start"]
                    delay(j, end)
                    gaps.append((x["end"], end, f"substitution heard {heard}", (id(words[i]), id(words[j]))))
            elif (j == i+2 and not path[i+1]["heardRequired"] and
                  [w["pathIndex"] for w in r["unprovenWords"]] == [i+1]):
                proof = _omission(path, i, k, events(), lp, second(), frame, left_out)
                if proof:
                    u, onset, part = proof
                    delay(u+1, onset)
                    gaps += [(x["end"], y["start"], "omission before corrective restart", None),
                             (path[u]["start"], onset, f"abandoned prefix {part}", None)]
                    if _opening_correction(path, events()[0]):
                        gaps.append((0., path[1]["start"], "corrected opening vowel", None))
                    r["unprovenWords"] = []
                    # Rebuild by occurrence. Other copies keep their own gates.
                    label = lambda w: f"{w['key']}:{w['modelWord']}"
                    r["compressedWords"] = [label(w) for w in path[1:-1] if w is not path[i+1] and w["pace"] < AP.MIN_PACE]
                    r["absentWords"] = [label(w) for h, w in enumerate(path)
                                        if h not in (i+1, j) and w.get("absenceMargin", 0) >= AP.ABSENCE_MIN]
                    r["_phantom"] = id(words[i+1])
    if r["hiddenRepeats"] and not gaps:
        disputed = [i for i, x in enumerate(path) if x["repeatMargin"] > AP.MAX_REPEAT_MARGIN]
        breaks = {}
        for i, (x, y) in enumerate(zip(path, path[1:])):
            if x["key"] == y["key"] and y["modelWord"] <= x["modelWord"] and y["start"] > x["end"]:
                proof = _restart(path, i, events(), letters, max_seconds)
                if proof:
                    breaks[i] = proof
        if not disputed or not all(i in breaks or i-1 in breaks for i in disputed):
            return []
        # Repeat scoring includes both neighbours and every insertion between.
        # Recompute on the identical path with only proven extra sounds excluded.
        # No word is ever approved on this diagnostic copy.
        clean = lp.copy()
        for i, (a, b, sound) in breaks.items():
            if any(st and st[0] == "arc" for st in states[round(a/frame):round(b/frame)]):
                return []
            seg = clean[round(a/frame):round(b/frame)]
            seg[:] = -1e4
            seg[:, 0] = 0
        check = [dict(w) for w in path]
        AP.local_evidence(AP.class_logprobs(clean), states, lat, check)
        if (any(w["repeatMargin"] > AP.MAX_REPEAT_MARGIN for w in check)
                or AP.unexplained_speech(clean, frame, states, lat, path)):
            return []
        for i, (a, b, sound) in breaks.items():
            delay(i+1, b)
            # An incompletely supported boundary word belongs to the abandoned attempt.
            gaps.append((a if _strong(path[i]) else path[i]["start"], b, f"abandoned continuation {sound}", None))
        r["hiddenRepeats"], r["hiddenRepeatSpans"], r["unexplainedSpeech"] = [], [], []
    elif r.get("unexplainedSpeech") and not gaps:
        slips = [g for i in range(len(path) - 1) if (g := _ahead(path, i, events(), letters, max_seconds))]
        clean = lp.copy()
        for a, b, _ in slips:
            seg = clean[round(a/frame):round(b/frame)]
            seg[:], seg[:, 0] = -1e4, 0
        if slips and not AP.unexplained_speech(clean, frame, states, lat, path):
            r["unexplainedSpeech"] = []
            gaps = [(a, b, f"skipped ahead to {sound} and went back", None) for a, b, sound in slips]
    return gaps


def _one_edit(a, b):
    """One consonant inserted, deleted or replaced is displayable."""
    if len(a) == len(b):
        return sum(c != d for c, d in zip(a, b)) <= 1
    if len(a) < len(b):
        a, b = b, a
    return any(a[:i] + a[i+1:] == b for i in range(len(a)))


def contrast(r, lp, frame, letters, max_seconds):
    """The decoder forced a weak word into its expected slot, then
    heard the phrase again. Require a whole alternative lexical stem
    in both free readings, including the internal vowels in phones."""
    if any(r.get(k) for k in ("ambiguousWith", "hiddenRepeats", "restartSubstitutions",
                              "compressedWords", "absentWords", "unexplainedSpeech", "_repairs")):
        return []
    words, path = r["words"], r["_path"][2]
    if len(words) != len(path) or any(A.is_formula(w["key"]) or _pos(w) != _pos(p)
            or w["word"] != p["modelWord"] for w,p in zip(words,path)):
        return []

    @lru_cache(None)
    def observed():
        return _events(lp, frame)

    def phones(a,b):
        return "".join(PN._collapse("".join(c for t,c,p in observed() if a <= t < b and p >= AP.HEARD)))

    def sound(w):
        return AP.skeleton_of("".join(AP.word_skeleton(*_pos(w))))

    for i in range(len(path)-2):
        x, y, z = path[i:i+3]
        if y["coverage"] == 1 or not _strong(x) or not _strong(z) or words[i+1].get("cut"):
            continue
        key, n = _pos(x)
        if _pos(y) != (key,n+1) or _pos(z) != (key,n+2):
            continue
        k = _corrected(path,i,i+2)
        a,b = x["end"], z["start"]
        if k is None or not a <= y["start"] < y["end"] <= b <= a+max_seconds:
            continue
        expected, variant = sound(y), AP.skeleton_of(phones(a,b))
        replay = path[k+1]
        if (not expected or AP.skeleton_of(phones(replay["start"],replay["end"])) != expected
                or len(set(variant)) < 3 or _one_edit(variant,expected)
                or expected in variant or variant in expected or not sound(x) or not sound(z)
                or not set(variant).difference(expected, sound(x)[-1], sound(z)[0])):
            continue
        spell = [h for h,t,u in letters() if a <= t <= u < b]
        if len(spell) != 1:
            continue
        # A CTC token may include the preceding word's final consonant.
        stem = phones(a,b).rstrip("َُِ")
        for h in (spell[0], spell[0].removeprefix(sound(x)[-1])):
            if (PH.skeleton(h) == variant and any(f.rstrip("َُِ") == stem for f in _forms().get(h, ()))
                    and all(variant != sound(w) for w in path[i:k+3])):
                return [(a,b,f"contrasting continuation {variant} before correction",None)]
    return []


def _broken_prefix(prefix, continuation, first, restart, streams, letters):
    """Prove a wrong continuation between two starts, not just a pause
    or a repeat. The forced times inside an abandoned attempt are unreliable."""
    text = [A.norm(PN.table()["ayahs"][k][n]["text"]) for k, n in prefix]
    tokens = [h for h, t, u in letters if first["start"] <= t and u < restart["start"]]
    if tokens[:len(text)] != text or len(tokens) <= len(text):
        return False
    want = "".join(c for k, n in prefix for c in AP.word_skeleton(k, n))
    nxt = "".join(AP.word_skeleton(*continuation))
    if not want or not nxt:
        return False
    extra = PH.skeleton("".join(tokens[len(text):]))
    if len(set(extra[:2])) < 2 or extra[0] == nxt[0]:
        return False
    endings = set()
    for stream in streams:
        # A forced start may reach back into the preceding attempt.
        def onset(w):
            return next((t for t, c, p in stream if w["start"] <= t < w["end"]
                         and c == want[0] and p >= AP.HEARD), None)
        a, b = onset(first), onset(restart)
        if a is None or b is None:
            return False
        heard = AP.skeleton_of("".join(c for t, c, p in stream if a <= t < b and p >= AP.HEARD))
        if not heard.startswith(want + extra[:2]):
            return False
        rest = heard[len(want):]
        if want in rest or nxt in rest:
            return False
        endings.add(rest)
    return len(endings) == 1


def false_starts(r, lp, frame, env, second, letters, follows, max_seconds):
    """An ayah opening tried repeatedly with incompatible continuations.
    Mask only the abandoned attempts and require the same outside reading."""
    alarms = r.get("hiddenRepeatSpans")
    if (not alarms or len(alarms) != len(r["hiddenRepeats"]) or not r["unexplainedSpeech"]
            or any(r.get(k) for k in ("ambiguousWith", "restartSubstitutions", "unprovenWords",
                                      "absentWords", "compressedWords", "incompleteFormulas", "recitationSlips"))):
        return None
    ws = r["words"]
    for i, first in enumerate(ws):
        if not i or first["modelWord"] or not follows(ws[i - 1], first):
            continue
        key = first["key"]
        starts = []
        for j in range(i, len(ws)):
            if ws[j]["key"] != key:
                break
            if not ws[j]["modelWord"]:
                starts.append(j)
        if len(starts) < 2:
            continue
        end = starts[-1]
        a, b = first["start"], ws[end]["start"]
        if b - a > max_seconds or not all(a <= s < t <= b for s, t in alarms):
            continue
        prefix = list(map(_pos, ws[i:starts[1]]))
        n = len(prefix)
        if (n < 2 or prefix != [(key, k) for k in range(n)] or end + n >= len(ws)
                or list(map(_pos, ws[end:end + n + 1])) != prefix + [(key, n)]
                or any(list(map(_pos, ws[x:y])) != prefix for x, y in zip(starts, starts[1:]))):
            continue
        streams = _events(lp, frame), _events(second(), frame)
        tokens = letters()
        if not all(_broken_prefix(prefix, (key, n), ws[x], ws[y], streams, tokens)
                   for x, y in zip(starts, starts[1:])):
            continue
        # The successful attempt must actually get past the disputed word.
        for w in ws[end:end + n + 1]:
            text = A.norm(PN.table()["ayahs"][key][w["modelWord"]]["text"])
            if (w["coverage"] != 1 or not any(h == text and w["start"] <= t and u < w["end"]
                                              for h, t, u in tokens)):
                return None
        expected = "".join(c for w in ws[end:end + n + 1] for c in AP.word_skeleton(*_pos(w)))
        heard = "".join(c for t, c, p in streams[1] if b <= t < ws[end + n]["end"] and p >= AP.HEARD)
        if AP.skeleton_of(heard) != expected:
            return None
        clean = lp.copy()
        mask = clean[int(np.ceil(a / frame)):int(np.ceil(b / frame))]
        mask[:] = -1e4
        mask[:, 0] = 0
        alt = AP.align_logprobs(clean, frame, env)
        if (alt.get("status") != "aligned" or alt.get("ambiguousWith")
                or alt.get("hiddenRepeats") or alt.get("unexplainedSpeech")):
            return None
        # Energy refinement can pull the restart back into the excision.
        for seq in (alt["words"], alt["_path"][2]):
            for w in seq:
                if w["start"] < b < w["end"]:
                    w["start"] = b
        signature = lambda seq: [(_pos(w), w["word"], w["start"], w["end"], w.get("cut")) for w in seq]
        if signature(alt["words"]) != signature(ws[:i] + ws[end:]):
            return None
        alt["_repairs"] = [(a, b, "abandoned ayah openings with conflicting continuations", None)]
        return alt, clean
