"""Independent acoustic checks for uncertain turns. Zero change to the
passage search vocabulary. A later occurrence never supplies this one's score."""

from itertools import groupby

import numpy as np

import align as A
import align_phone as AP
import phonetic as PH
import phones as PN
import tails as T
from reentry import _events, _pos

BLOCK = (
    "ambiguousWith",
    "compressedWords",
    "absentWords",
    "hiddenRepeats",
    "restartSubstitutions",
    "unexplainedSpeech",
    "incompleteFormulas",
)


def match(x, others, tol):
    candidates = [
        y
        for y in others
        if _pos(y) == _pos(x)
        and not y.get("cut")
        and abs(y["start"] - x["start"]) <= tol
        and min(y["end"], x["end"]) > max(y["start"], x["start"])
    ]
    return candidates[0] if len(candidates) == 1 else None


def own(w, events):
    return {
        c for t, c, p in events if w["start"] <= t < w["end"] and p >= AP.HEARD and c in AP.word_skeleton(*_pos(w))
    }


def exact(w, letters):
    text = A.norm(PN.table()["ayahs"][w["key"]][w["modelWord"]]["text"])
    return any(a == text and w["start"] - AP.OWN_PAD <= (t + u) / 2 < w["end"] + AP.OWN_PAD for a, t, u in letters)


def groups(words):
    return [(k, list(g)) for k, g in groupby(words, _pos)]


def extra_copies(old, alt, events, letters):
    """An undercounted adjacent repeat. Both paths must have the same
    sequence after run-length compression. Require separate timed word
    onsets in both independent free streams, including the original copy."""
    if alt.get("status") != "aligned" or any(alt.get(k) for k in BLOCK):
        return False
    if len(alt["_path"][2]) != len(alt["words"]):
        return False
    if any(not w["heardRequired"] or not w["deletionMargin"] > 0 for w in old["_path"][2]):
        return False
    a, b = groups(old["words"]), groups(alt["_path"][2])
    if [k for k, _ in a] != [k for k, _ in b]:
        return False
    changed = [(u, v) for (_, u), (_, v) in zip(a, b) if len(u) != len(v)]
    if len(changed) != 1 or len(changed[0][0]) >= len(changed[0][1]):
        return False
    u, v = changed[0]
    if any(w.get("cut") or A.is_formula(w["key"]) for w in old["words"] + alt["words"]):
        return False
    weak = {(w["key"], w["modelWord"], w["start"]) for w in old["unprovenWords"]}
    for (_, xs), (_, ys) in zip(a, b):
        if len(xs) != len(ys):
            continue
        for x, y in zip(xs, ys):
            if f"{x['key']}:{x['modelWord']}" in old["absentWords"] and not (
                y["coverage"] == 1 and exact(y, letters)
            ):
                return False
            if max(x["start"], y["start"]) >= min(x["end"], y["end"]):
                # The primary can squeeze an interior word into a neighbour.
                # In that case both witnesses must locate it independently.
                if (
                    not any(
                        k == x["key"] and n == x["modelWord"] and x["start"] <= t < x["end"] for k, n, t in weak
                    )
                    or y["coverage"] != 1
                    or not exact(y, letters)
                ):
                    return False
    key, n = _pos(v[0])
    want = PH.skeleton(PN.table()["ayahs"][key][n]["text"])
    skeleton = AP.word_skeleton(key, n)
    if len(set(want)) < 2 or not skeleton:
        return False
    if any(x["end"] > y["start"] for x, y in zip(v, v[1:])):
        return False
    for w in v:
        if not (w["support"] == 1 and w["deletionMargin"] > 0):
            return False
        onset = next(
            (t for t, c, p in events if w["start"] <= t < w["end"] and c == skeleton[0] and p >= AP.HEARD), None
        )
        if onset is None or not any(
            w["start"] <= t < w["end"] and PH.skeleton(word).startswith(want[:2]) for word, t, _ in letters
        ):
            return False
    # No additional weak claims elsewhere. Reject a competing omitted
    # occurrence anywhere in the primary path.
    if any((w["key"], w["modelWord"]) != (key, n) for w in alt["unprovenWords"]):
        return False
    return True


def boundary_indices(path, solid, follows, limit):
    """At most one weak prefix and suffix per straight run. A turn into
    an earlier position requires independent anchors in both runs."""
    starts = [0]
    for i in range(1, len(path)):
        x, y = path[i - 1 : i + 1]
        if not follows(x, y):
            if x["key"] != y["key"]:
                # Bound the runs at an earlier ayah replay. Neither side
                # of this jump can receive credit from the other.
                if y["modelWord"] or _pos(y) not in map(_pos, path[:i]):
                    return set()
            elif y["modelWord"] > x["modelWord"]:
                return set()
            starts.append(i)
    bounds = list(zip(starts, starts[1:] + [len(path)]))
    anchors = [[i for i in solid if a <= i < b] for a, b in bounds]
    out = set()
    for j, ((a, b), idx) in enumerate(zip(bounds, anchors)):
        if not idx:
            continue
        if idx[0] - a <= limit and (not j or anchors[j - 1] and path[a - 1]["key"] == path[a]["key"]):
            out.update(range(a, idx[0]))
        if b - 1 - idx[-1] <= limit and (
            b == len(path) or anchors[j + 1] and path[b - 1]["key"] == path[b]["key"]
        ):
            out.update(range(idx[-1] + 1, b))
    return out


def edge_proof(x, y, main, second):
    """A free sound on the original clock plus a positive leave-one-out
    score and locally heard consonants in the independent search."""
    if not y or x.get("cut") or not x["heardRequired"] or not x["pace"] >= AP.MIN_PACE:
        return False
    return (
        x["deletionMargin"] > 0
        and y["deletionMargin"] >= AP.MIN_DELETION_MARGIN
        and y["support"] == 1
        and y["coverage"] >= AP.WEAK_COVERAGE
        and bool(own(x, main) & own(y, second))
        and len(own(y, second)) >= 2
    )


def collapsed(r, lp, frame, env, second, letters, penalty):
    """Recover a single adjacent repeat absorbed into one long word.

    A positive local repeat margin is only a search hint. Require a separate
    attack in each free phone stream and a complete letter token at both
    starts. All surrounding word identities and times must stay unchanged.
    """
    if any(r.get(k) for k in BLOCK) or r.get("unprovenWords") or r.get("cutWordsNotShown"):
        return None
    old = r["_path"][2]
    candidates = [i for i, w in enumerate(old) if w.get("repeatMargin", 0) > 0
                  and w["end"] - w["start"] >= 2 * PH.PAUSE and not A.is_formula(w["key"])]
    if len(candidates) != 1 or len(old) != len(r["words"]):
        return None
    i = candidates[0]
    w = old[i]
    form = AP.word_form(*_pos(w))
    if (not 0 < i < len(old) - 1 or len(form) < 2 or form[0] not in AP.CONSONANTS
            or w.get("cut") or any(_pos(old[j]) == _pos(w) for j in (i-1, i+1))):
        return None
    events = _events(lp, frame)

    def attacks(stream, word):
        sounds = [c for t, c, p in stream if word["start"] <= t < word["end"] and p >= AP.HEARD]
        return sum(tuple(pair) == form[:2] for pair in zip(sounds, sounds[1:]))

    if attacks(events, w) != 2:
        return None
    q = second()
    ref = AP.align_logprobs(q, frame, env)
    expected = list(map(_pos, old))
    expected.insert(i, _pos(w))
    if (ref.get("status") != "aligned" or any(ref.get(k) for k in BLOCK)
            or ref.get("unprovenWords") or list(map(_pos, ref["words"])) != expected):
        return None
    alt = AP.align_logprobs(lp, frame, env, {"P_REPEAT": penalty})
    if (alt.get("status") != "aligned" or any(alt.get(k) for k in BLOCK)
            or alt.get("unprovenWords") or list(map(_pos, alt["words"])) != expected):
        return None
    ws, other = alt["_path"][2], ref["_path"][2]
    if any(list(map(_pos, path)) != expected for path in (ws, other)):
        return None
    if any(x["start"] != y["start"] or x["end"] != y["end"] or x.get("cut") != y.get("cut")
           for x, y in zip(old[:i]+old[i+1:], ws[:i]+ws[i+2:])):
        return None
    if ws[i]["start"] != w["start"] or ws[i+1]["end"] != w["end"]:
        return None
    witness = _events(q, frame)
    text = A.norm(PN.table()["ayahs"][w["key"]][w["modelWord"]]["text"])
    for x, y in zip(ws[i:i+2], other[i:i+2]):
        lo, hi = max(x["start"], y["start"]), min(x["end"], y["end"])
        if [h for h, a, b in letters() if lo <= (a+b)/2 < hi] != [text]:
            return None
        if (attacks(events, x) != 1 or attacks(witness, y) != 1
                or not edge_proof(x, y, events, witness)
                or any(abs(x[k] - y[k]) > 4 * frame for k in ("start", "end"))):
            return None
    alt["recoveredBy"] = "adjacent repeat confirmed by three readings"
    return alt


def confirm(r, frame, env, second, letters, tol, penalty):
    """A repeat-count proposal can only add adjacent copies. Preserve
    a single insertion's complete evidence for downstream audit."""
    if (
        not r["unexplainedSpeech"]
        or r.get("ambiguousWith")
        or not r["unprovenWords"]
        or r.get("compressedWords")
        or r.get("incompleteFormulas")
        or r.get("restartSubstitutions")
        or r.get("hiddenRepeats")
        or any(w.get("cut") or A.is_formula(w["key"]) for w in r["words"])
    ):
        return None
    q = second()
    alt = AP.align_logprobs(q, frame, env, {"P_REPEAT": penalty})
    if not extra_copies(r, alt, _events(q, frame), letters()):
        return None
    # A collapsed repeat shifts its following word. Only include that
    # neighbour when the letter witness independently places it there.
    u, v = next((u, v) for (_, u), (_, v) in zip(groups(r["words"]), groups(alt["words"])) if len(u) != len(v))
    limit = v[-1]["end"]
    words = alt["words"]
    j = words.index(v[-1]) + 1
    if j < len(words) and words[j]["coverage"] == 1 and exact(words[j], letters()):
        limit = words[j]["end"]
    for span in r["unexplainedSpeech"]:
        a, b = map(float, span.split()[0].split("-"))
        if a < v[0]["start"] - tol or b > limit + tol:
            return None
    alt["witness"] = {"jointRepeat": {"copies": len(v), "previous": len(u), "starts": [w["start"] for w in v]}}
    alt["unprovenWords"] = []
    alt["recoveredBy"] = "primary order, independent phone and letter repeat onsets"
    return alt


def _same_reading(path, other, tol, limit, follows):
    """The second model's word for each path word. Only at the clip's own ends may one
    reading have up to `limit` faint words the other lacks (None here; 8:72: two before the
    first word, one after the last), never a repeat. Between the ends both must be the same, one way only."""
    if list(map(_pos, path)) == list(map(_pos, other)):
        return other
    found = []
    for d in range(-limit, limit + 1):
        shared = range(max(0, -d), min(len(path), len(other) - d))
        if (
            shared
            and all(follows(x, y) for ws, a, b in ((path, shared[0], shared[-1]), (other, shared[0] + d, shared[-1] + d))
                    for part in (ws[:a + 1], ws[b:]) for x, y in zip(part, part[1:]))
            and abs(len(other) - d - len(path)) <= limit
            and all(_pos(path[i]) == _pos(other[i + d]) for i in shared)
            and abs(path[shared[0]]["start"] - other[shared[0] + d]["start"]) <= tol
        ):
            found.append([other[i + d] if i in shared else None for i in range(len(path))])
    return found[0] if len(found) == 1 else None


def _cut_suffix(f, prev, w, main, second, letters, env, audio):
    """A cut can remove the suffix after a heard onset. Check only the
    final occurrence, with continuous voice to EOF and no competing text."""
    duration = len(audio) / 16000
    if (w.get("cut") != "tail" or w.get("headMissing") or not w.get("tailMissing")
            or not w["heardRequired"] or not w["deletionMargin"] > 0
            or not 0 <= w["start"] - prev["end"] <= PH.PAUSE or duration - w["start"] > PH.EDGE
            or f["at"] != round(duration, 2) or f["heard"] or not f["claimed"]):
        return False
    want = "".join(AP.word_skeleton(*_pos(w)))
    prefix = want[:-w["tailMissing"]]
    if not prefix or prefix + f["claimed"] != want or AP.word_skeleton(*_pos(prev))[-1:] == (prefix[0],):
        return False
    since = w["start"]
    # A single borrowed spike cannot establish a new word.
    peaks = [t for t, c, p in main if since <= t < w["end"] and c in prefix and p >= AP.SLIP_OTHER_MIN]
    if len(peaks) < 2 or any(u >= since for _, _, u in letters):
        return False
    def heard(events):
        return AP.skeleton_of("".join(c for t, c, p in events if t >= since and p >= AP.HEARD))
    if heard(main) != prefix or heard(second) not in ("", prefix):
        return False
    # The CTC spike may precede a sustained sound. A quiet outro cannot
    # account for the missing letters.
    tail = env[round(since / A.ENV_HOP):]
    return bool(len(tail) and np.min(tail) >= np.percentile(env, 90) - 20
                and np.median(T.voicing(audio[round(since * 16000):])) > 0.4)


def edges(r, path, solid, doubt, findings, settled, follows, limit, audio, lp, frame, tol, witness):
    candidates = boundary_indices(path, solid, follows, limit) & doubt
    conflicts = [f for f in findings if f not in settled and f["kind"] == "claimed-not-heard" and f.get("words")]
    if not (candidates or conflicts) or any(r.get(k) for k in BLOCK) or r.get("_repairs"):
        return {}
    q = witness()
    env_db = A.envelope(audio)
    ref = AP.align_logprobs(q, frame, env_db)
    if ref.get("status") != "aligned" or any(ref.get(k) for k in BLOCK):
        return {}
    other = _same_reading(path, ref["_path"][2], tol, limit, follows)
    if other is None:
        return {}
    main, second = _events(lp, frame), _events(q, frame)
    out = {}
    for i in candidates:
        w = path[i]
        y = match(w, ref["_path"][2], tol)
        if y is other[i] and edge_proof(w, y, main, second):
            out[i] = dict(
                key=w["key"],
                modelWord=w["modelWord"],
                start=w["start"],
                end=w["end"],
                evidence="independent boundary",
                margin=y["deletionMargin"],
            )
    # A cut suffix needs a proved prefix and a common last complete word.
    # For other claims require the full letter and phone witnesses below.
    for f in conflicts:
        indices = [
            i
            for i, w in enumerate(path)
            if any(_pos(w) == (key, n) and w["start"] == t and w["end"] == u for key, n, t, u in f["words"])
        ]
        if len(indices) != len(f["words"]) or any(A.is_formula(path[i]["key"]) for i in indices):
            continue
        if min(indices) and max(indices) < len(path) - 1 and len({path[i]["key"] for i in indices}) == 1:
            continue
        letters = r["_letters"]()
        if (indices == [len(path) - 1] and len(path) - 2 in solid and len(findings) == 1
                and path[-1].get("cut") == "tail" and path[-2]["key"] == path[-1]["key"]
                and follows(path[-2], path[-1]) and other[-2] is ref["_path"][2][-1]
                and match(path[-2], ref["_path"][2], tol) is other[-2]
                and other[-2]["coverage"] == path[-2]["coverage"] == 1
                and _cut_suffix(f, path[-2], path[-1], main, second, letters, env_db, audio)):
            settled.append(f)
            continue
        if all(
            other[i] is not None
            and match(path[i], ref["_path"][2], tol) is other[i]
            and other[i]["deletionMargin"] > 0
            and other[i]["coverage"] >= AP.WEAK_COVERAGE
            and exact(other[i], letters)
            for i in indices
        ):
            settled.append(f)
    return out


def _shown(r):
    """The decoded path without the clip-edge fragments it hides."""
    hidden = {w["start"] for w in r["cutWordsNotShown"]}
    return [w for w in r["_path"][2] if w["start"] not in hidden]


def _same(x, others):
    """The word of `others` that is the same one at the same moment: most of the shorter shared."""
    shared = lambda y: min(x["end"], y["end"]) - max(x["start"], y["start"])
    return next((y for y in others if _pos(x) == _pos(y)
                 and shared(y) >= 0.5 * min(x["end"] - x["start"], y["end"] - y["start"])), None)


def left_out(r, lp, frame, env, second, letters, follows, quiet, tol):
    """A word at the end of a phrase that is then restarted, or at a clip's mid-ayah start, which
    the main model barely hears and its path leaves out unnoticed (a long faint «الله»: 8:72,
    3:173; an opening «هُوَ»: 59:22). The second model must hear it clearly between the same two
    words, the letter model spell it there and nothing else up to the next word (a takbir), and
    the reading with the second model's sound in its place must add only such words."""
    path = _shown(r)
    ayah = lambda x, y: x["key"] == y["key"] and not A.is_formula(x["key"])
    slots = [k for k in range(1, len(path)) if ayah(path[k - 1], path[k]) and path[k]["modelWord"] <= path[k - 1]["modelWord"]]
    if path and not A.is_formula(path[0]["key"]) and path[0]["modelWord"] > 0:
        slots.insert(0, 0)
    if not slots:
        return None
    q = second()
    ref = AP.align_logprobs(q, frame, env)
    if ref.get("status") != "aligned":
        return None
    other, loud = _shown(ref), np.percentile(env, 90) - quiet
    added = []
    for k in slots:
        before, after = path[k - 1] if k else None, path[k]
        j = next((j for j, y in enumerate(other) if y is _same(after, other)), 0) - 1
        y = other[j] if j >= 0 else None
        if (
            not y
            or not ayah(y, after)
            or "cut" in y
            or not (y["deletionMargin"] or 0) >= AP.MIN_DELETION_MARGIN
            or not (follows(before, y) and j and _same(before, other) is other[j - 1] if k else follows(y, after) and not j)
            or np.percentile(env[int(y["start"] / A.ENV_HOP):int(y["end"] / A.ENV_HOP) + 1], 90) < loud
            # Its first letter too, within two of the model's frames: one it fills in before the sound was cut off (72:7).
            or env[int(y["start"] / A.ENV_HOP):int((y["start"] + 2 * frame) / A.ENV_HOP) + 1].max() < loud
        ):
            continue
        said = [(h, t, u) for h, t, u in letters() if y["start"] <= (t + u) / 2 < other[j + 1]["start"]]
        if len(said) == 1 and exact(y, said):
            added.append((k, y))
    if not added:
        return None
    mixed = lp.copy()
    for _, y in added:
        span = slice(round(y["start"] / frame), round(y["end"] / frame))
        mixed[span] = q[span]
    alt = AP.align_logprobs(mixed, frame, env)
    if alt.get("status") != "aligned" or any(len(alt.get(b) or ()) > len(r.get(b) or ()) for b in BLOCK):
        return None
    want = list(path)
    for k, y in reversed(added):
        want.insert(k, y)
    got = _shown(alt)
    if [(_pos(w), w.get("cut")) for w in got] != [(_pos(w), w.get("cut")) for w in want] \
            or any(abs(a["start"] - b["start"]) > tol for a, b in zip(got, want)):
        return None
    alt["witness"] = {"leftOut": [{"key": y["key"], "modelWord": y["modelWord"], "start": y["start"]} for _, y in added]}
    return alt, mixed


def terminal(audio, r, frame, env, witness, letters, tol):
    """Test a stop one word later. Both rate views must independently
    restore exactly one previously recited word, changing no other ID.
    The unmodified second model must hear the ending on its own clock."""
    if any(r.get(k) for k in BLOCK) or not r.get("unprovenWords"):
        return None
    old = list(map(_pos, r["words"]))
    if any(A.is_formula(k) for k, n in old) or any(w.get("cut") for w in r["words"]):
        return None
    turns = [i for i in range(1, len(old)) if old[i][0] == old[i - 1][0] and old[i][1] <= old[i - 1][1]]
    possible = {}
    for i in turns:
        k, n = old[i - 1]
        if (k, n + 1) in old and old.count(old[i - 1]) > 1 and old.count(old[i]) > 1:
            possible[i] = old[:i] + [(k, n + 1)] + old[i:]
    if not possible:
        return None
    from scipy.signal import resample_poly

    views = []
    for up, down in ((5, 4), (4, 5)):
        lp, dt = PH.logprobs(resample_poly(audio, up, down))
        dt *= down / up
        alt = AP.align_logprobs(lp, dt, env)
        if alt.get("status") != "aligned" or any(alt.get(k) for k in BLOCK):
            return None
        ids = list(map(_pos, alt["words"]))
        possible = {i: v for i, v in possible.items() if v == ids}
        if (
            list(map(_pos, alt["_path"][2][-len(ids) :])) != ids
            or not possible
            or any(w.get("cut") for w in alt["words"][:-1])
        ):
            return None
        views.append((alt, lp, dt, _events(lp, dt)))
    if len(possible) != 1:
        return None
    (i,) = possible
    alt, lp, dt, heard = views[0]
    ws, other = alt["words"], views[1][0]["words"]
    # Even when the voices overlap the next onset must be localized.
    if any(
        abs(a["start"] - b["start"]) > tol
        for a, b in zip(ws, other)
        if _pos(a) in (ids[i - 1], ids[i], ids[i + 1])
    ):
        return None
    q = witness()
    ref = AP.align_logprobs(q, frame, env)
    if ref.get("status") != "aligned" or any(ref.get(k) for k in BLOCK):
        return None
    events = _events(q, frame)
    confirmed = []
    for j, w in enumerate(ws):
        if _pos(w) != ids[i]:
            continue
        y = match(w, ref["_path"][2], tol)
        end = ws[j + 1]["start"] if j + 1 < len(ws) else len(audio) / 16000
        if not y or y["coverage"] != 1 or not y["deletionMargin"] > 0:
            return None
        if j + 1 < len(ws) and ids[j + 1] == (ids[i][0], ids[i][1] + 1) and y["end"] > end:
            # A long terminal vowel under the next onset. Use the original
            # witness boundary only with an independently proven successor.
            z = next(
                (
                    b
                    for a, b in zip(ref["_path"][2], ref["_path"][2][1:])
                    if a is y and _pos(b) == ids[j + 1] and abs(b["end"] - ws[j + 1]["end"]) <= tol
                ),
                None,
            )
            if (
                not z
                or z["coverage"] != 1
                or not z["deletionMargin"] > 0
                or not y["end"] <= z["start"] < ws[j + 1]["end"]
            ):
                return None
            end = ws[j + 1]["start"] = z["start"]
            alt["_path"][2][-len(ws) + j + 1]["start"] = end
        cs = iter(c for t, c, p in events if y["start"] <= t < min(end, y["end"]) and p >= AP.HEARD)
        if not all(c in cs for c in AP.word_skeleton(*_pos(w))):
            return None
        if not own(w, heard) & own(other[j], views[1][3]):
            return None
        w["end"] = min(end, y["end"])
        alt["_path"][2][-len(ws) + j]["end"] = w["end"]
        confirmed.append(w["start"])
    for j in (h for h in range(1, len(ws)) if ids[h] == ids[i + 1] and ids[h - 1] == ids[i]):
        # Require the re-entered word in this copy too. Its next word
        # must be strongly supported, not just a spare onset vowel.
        original = r["words"][j - 1 if j > i else j]
        if (
            j + 1 >= len(ws)
            or ws[j]["support"] != 1
            or ws[j + 1]["coverage"] < AP.WEAK_COVERAGE
            or not (
                set(AP.word_skeleton(*ids[j])) <= own(ws[j], heard)
                or (exact(ws[j], letters()) or exact(original, letters()))
                and own(ws[j], heard) & own(other[j], views[1][3])
            )
        ):
            return None
    alt["unprovenWords"] = [w for w in alt["unprovenWords"] if _pos(w) != ids[i]]
    # A rate transform may truncate an unrelated final word. Keep the original
    # full edge only when the other view also says it whole.
    if ws[-1].get("cut"):
        tail = r["words"][-1]
        if other[-1].get("cut") or tail["start"] < ws[-2]["end"] or tail["coverage"] < AP.WEAK_COVERAGE:
            return None
        ws[-1] = tail.copy()
        alt["_path"][2][-1].update(r["_path"][2][-1])
    alt["witness"] = {"terminal": {"starts": confirmed, "reentry": ws[i + 1]["start"]}}
    alt["recoveredBy"] = "terminal word confirmed at both rates and in independent free phones"
    return alt, lp, dt


def spoken(w, events):
    """Complete free consonant sequence inside this occurrence, with
    a vowel too for a single consonant shared with a neighbour."""
    if (w.get("cut") or w["coverage"] != 1 or w["support"] != 1 or not w["heardRequired"]
            or not w["deletionMargin"] > 0 or not w.get("absenceMargin", 0) <= 0):
        return False
    free = "".join(c for t, c, p in events if w["start"] <= t < w["end"] and p >= AP.HEARD)
    want = "".join(AP.word_skeleton(*_pos(w)))
    if not want or AP.skeleton_of(free) != want:
        return False
    if len(want) > 1:
        return True
    form, stream = AP.word_form(*_pos(w)), iter(free)
    return len(form) > 1 and all(c in stream for c in form)
