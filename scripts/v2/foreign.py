"""Speech around the recitation that is not Quran: a spoken intro or outro, a prayer's
takbir between two ayahs. It is left untitled and the recitation is aligned without it.

Positive evidence only. The main model must hear enough letters there that fit no place in
the Quran (or the takbir itself), and the second model must not read Quran there either.
Speech the main model barely hears proves nothing, so faint recitation stays with the
engine's other rules."""
from __future__ import annotations

from functools import lru_cache
import numpy as np

import align as A
import align_phone as AP
import phones as PN
import tails as T

# Share of a stretch's phonemes that must change before it reads as any text in the Quran.
# Of 4,604 stretches of real recitation (clean, echoing, noisy, muffled, under a second
# voice) both models together call 1 not Quran, and none by the silent-model route.
NOT_QURAN = 0.45
MIN_LETTERS = 14       # phonemes heard: shorter speech fits some verse by chance
# The second model knows only recitation: other languages leave it nearly silent, while
# recitation the main model hears is never heard this much less by it.
SILENT_SHARE = 0.65
PAUSE = 0.5            # s without a phoneme between the recitation and the other speech
VERSE = 0.2            # any MIN_LETTERS of it fitting a verse this well are recitation (95% of it does)
OTHER_LETTERS = 10     # the same for the second model's own reading, against the recited surah only
TALK = "speech that is not Quran"
UNCLEAR = "unclear sound at the clip's edge"
TAKBIR = "formula:takbir"
CALL = "formula:takbir_end"    # the same words, said after the last verse
TAKBIR_FIT = 0.35      # as above, against the takbir
TAKBIR_LETTERS = 7     # «allahu» and a consonant of «akbar»
# What speakers close with. It borrows the Quran's words («ٱلْحَمْدُ لِلَّهِ»), so it must fit
# the phrase clearly better than any verse, its own part («ٱلصَّلَاةُ») included.
CLOSING = "ءَلحَمدُلِلَاهِوَصَلَاتُوَسَلَامُعَلَارَسُۥلِلَاه"
CLOSING_BETTER = 0.1
MAX_LETTERS = 600      # about a minute of talk: longer is not judged (the search is slow), and holds
EDGE = 0.1             # s a word's edge may reach into the stretch (frames, refined onsets)
UNCLEAR_S = 4.0        # s at the clip's very start or end that may stay unread (unclear)
UNCLEAR_LETTERS = 8    # phonemes: fewer (a cut word) fit some verse by chance
CLEAR_VERSE = 0.1      # nothing but a verse reads like this
UNCLEAR_VERSE = 0.3    # three seconds of another recitation read at most 0.14; English 0.48
KEEP = 0.3             # s: no word of the recitation may move more than this


@lru_cache(None)
def _corpus() -> tuple[np.ndarray, dict[str, int]]:
    """Every phoneme of the Quran in order (a held one once), as numbers."""
    forms = ["".join(PN._collapse(r["wasl"])) for rows in PN.table()["ayahs"].values() for r in rows]
    code = {c: i for i, c in enumerate(sorted(set(AP._inverse().values()) | set("".join(forms))))}
    return np.array([code[c] for c in "".join(forms)]), code


@lru_cache(4096)
def _verse(heard: str) -> float:
    """How far `heard` is from the nearest text of the Quran."""
    return _fit(heard, _corpus()[0])


def _fit(heard: str, text: np.ndarray) -> float:
    """Fewest changes that turn `heard` into some stretch of `text`, per phoneme heard."""
    code = _corpus()[1]
    cost, at = np.zeros(len(text) + 1, np.int32), np.arange(len(text) + 1, dtype=np.int32)
    for i, ch in enumerate(heard):
        step = np.empty_like(cost)
        step[0] = i + 1
        step[1:] = np.minimum(cost[:-1] + (text != code[ch]), cost[1:] + 1)
        cost = np.minimum.accumulate(step - at) + at      # letters of the text left unsaid
    return float(cost.min()) / max(1, len(heard))


def _heard(lp: np.ndarray, frame: float, a: float, b: float) -> str:
    inv = AP._inverse()
    return "".join(PN._collapse("".join(inv[i] for t, i in AP.greedy(lp) if a <= t * frame < b)))


def _takbir(heard: str) -> bool:
    _, code = _corpus()
    once = "".join("".join(PN._collapse(r["wasl"])) for r in PN.table()["formulas"][TAKBIR])
    return len(heard) >= TAKBIR_LETTERS and "ل" in heard.split("ك")[0] and "ك" in heard and \
        _fit(heard, np.array([code[c] for c in once * (2 + len(heard) // len(once))])) <= TAKBIR_FIT


def _calls(heard: str) -> bool:
    """A takbir begun by one voice and said by another over it: «allahu... allahu akbar»."""
    allah, akbar = ("".join(PN._collapse(r["wasl"])) for r in PN.table()["formulas"][TAKBIR])
    return len(heard) >= TAKBIR_LETTERS and "ك" in heard and \
        _fit(heard, np.array([_corpus()[1][c] for c in allah * 2 + akbar])) <= TAKBIR_FIT


def _closing(heard: str) -> bool:
    if len(heard) < MIN_LETTERS or "ص" not in heard:
        return False
    fit = _fit(heard, np.array([_corpus()[1][c] for c in CLOSING]))
    return fit <= TAKBIR_FIT and fit <= _verse(heard) - CLOSING_BETTER


def _not_quran(main: str, other: str) -> bool:
    odd = lambda h: len(h) >= MIN_LETTERS and _verse(h) >= NOT_QURAN
    return odd(main) and (odd(other) or len(other) < MIN_LETTERS and len(other) <= SILENT_SHARE * len(main))


def _verse_read(heard: list[str]) -> bool:
    """One model reads a verse there letter for letter, or both nearly so: no call. «Allah» and
    a murmur alone come within one letter of some verse (10:12)."""
    fits = [_verse(h) if len(h) >= UNCLEAR_LETTERS and not (_calls(h) or _takbir(h)) else 1.0 for h in heard]
    return min(fits) == 0 or max(fits) <= CLEAR_VERSE


def _mixed(heard: str) -> bool:
    """Part of the stretch reads as a verse: recitation followed or preceded by talk."""
    return any(_verse(heard[i:i + MIN_LETTERS]) <= VERSE
               for i in range(0, len(heard) - MIN_LETTERS + 1, 2))


def _surah(heard: str, keys: set[str]) -> bool:
    """The second model hears a verse of the surah being recited. It completes verses from
    memory, so a verse from anywhere (a prayer borrows many) does not count."""
    text = "".join("".join(PN._collapse(r["wasl"])) for k, rows in PN.table()["ayahs"].items()
                   if k.split(":")[0] in keys for r in rows)
    text = np.array([_corpus()[1][c] for c in text])
    return len(heard) >= OTHER_LETTERS and any(
        _fit(heard[i:i + MIN_LETTERS], text) <= VERSE for i in range(0, max(1, len(heard) - MIN_LETTERS + 1), 2))


def _recited(heard: str, words: list[tuple[str, int]], before: bool) -> bool:
    """The piece next to the recitation reads as the words the Quran has there: a faint
    or cut word of it, not talk."""
    rows = PN.table()["ayahs"]
    text = "".join("".join(PN._collapse(rows[k][w][form])) for k, w in words for form in ("wasl", "stop"))
    if not heard or not text:
        return False
    if len(heard) < 4:                       # «...رَا» of a clipped «حَصِيرًا»
        own = ["".join(PN._collapse(rows[k][w][form])) for k, w in words[-1 if before else 0:][:1]
               for form in ("wasl", "stop")]
        return any(o.endswith(heard) if before else o.startswith(heard) for o in own)
    return _fit(heard, np.array([_corpus()[1][c] for c in text])) <= TAKBIR_FIT


@lru_cache(None)
def _pairs_said() -> frozenset:
    """Every two words that follow each other in the Quran, as the letter model writes them."""
    rows = [[A.norm(r["text"]) for r in v] for v in PN.table()["ayahs"].values()]
    return frozenset(p for v in rows for p in zip(v, v[1:]))


def sounding(onsets: list[float], a: float, b: float) -> float:
    """Seconds of a-b from its first sound to its last, the silence around it aside."""
    inside = [t for t in onsets if a <= t < b]
    return min(b, inside[-1] + PAUSE) - inside[0] if inside else 0.0


def unclear(heard: list[str], words: list[str], seconds: float, path: list[dict], before: bool) -> bool:
    """A few seconds at the clip's edge that nobody can read: a cut word, a second voice, a
    question before the recitation. It stays untitled; the sound is not touched. Refused
    when it is Quran after all: either phoneme model reads a verse there, or the letter model
    writes two words that follow each other in the Quran, or the recitation's own edge word
    again, or one of the three it has next to it."""
    if seconds > UNCLEAR_S or any(len(h) >= UNCLEAR_LETTERS and _verse(h) <= UNCLEAR_VERSE for h in heard) \
            or any(p in _pairs_said() for p in zip(words, words[1:])):
        return False
    ayah = [w for w in path if not A.is_formula(w["key"])]
    if not ayah:
        return False
    order = [(k, w) for k, rows in PN.table()["ayahs"].items() for w in range(len(rows))]
    i = order.index((ayah[0 if before else -1]["key"], ayah[0 if before else -1]["modelWord"]))
    near = order[max(0, i - 3):i + 1] if before else order[i:i + 4]
    return not {A.norm(PN.table()["ayahs"][k][w]["text"]) for k, w in near} & set(words)


def _solid(w: dict) -> bool:
    """A word the recitation is known to hold: never left out."""
    return w["support"] == 1 and w["coverage"] > AP.WEAK_COVERAGE \
        and w.get("deletionMargin", 0) >= AP.MIN_DELETION_MARGIN and w["pace"] >= AP.MIN_PACE


def _stretches(path: list[dict], onsets: list[float], length: float) -> list[tuple[float, float, bool]]:
    """(start, end, beside whole ayahs only) of each place other speech can stand, shortest
    first: before the first word, after the last, or between one ayah's last word and the
    next one's first. Each is cut at a pause, since the decoder stretches words, or forces
    a formula, over speech it has no text for."""
    pauses = [(s, t - 0.04) for s, t in zip(onsets, onsets[1:]) if t - s >= PAUSE]
    solid = [w for w in path if _solid(w)]
    if not solid:
        return []
    ends = lambda w: A.is_formula(w["key"]) or w["modelWord"] == len(PN.table()["ayahs"][w["key"]]) - 1
    starts = lambda w: A.is_formula(w["key"]) or w["modelWord"] == 0
    first, last = solid[0], solid[-1]
    until = lambda s: max((w for w in path if w["start"] < s), key=lambda w: w["start"])
    out = [(0.0, t, starts(first)) for _, t in pauses if t <= first["start"] + 0.1]
    if not out and path[0]["start"] > 0:
        out = [(0.0, path[0]["start"], starts(path[0]))]
    out += [(t, length, ends(until(s + 0.04))) for s, t in reversed(pauses) if t > last["start"] and s >= last["start"]]
    call = next((i for i, w in enumerate(path) if w["key"] == CALL), 0)
    if call and all(w["key"] == CALL for w in path[call:]) and ends(path[call - 1]):
        # Two voices say it over each other (107:7). The verse keeps its last letter.
        out.append((max(path[call]["start"] - 0.04, path[call - 1].get("emitEnd", path[call - 1]["end"]) + 0.04), length, True))
    for x, y in zip(path, path[1:]):
        if ends(x) and starts(y):
            out += [(t, y["start"], True) for s, t in reversed(pauses) if x["start"] <= s and t < y["start"]]
    return out


def _spans(result: dict) -> list[tuple[float, float]]:
    return [tuple(float(x) for x in s.split(" ")[0].split("-")) for s in result["unexplainedSpeech"]]


def _beside(path: list[dict], lp, frame: float, a: float, b: float, pauses: list[float]) -> bool:
    """True when the piece of a-b nearest the recitation is recitation itself."""
    order = [(k, w) for k, rows in PN.table()["ayahs"].items() for w in range(len(rows))]
    ayah = [w for w in path if not A.is_formula(w["key"]) and _solid(w)]
    after = next((w for w in ayah if w["start"] >= b - EDGE), None)
    before = next((w for w in reversed(ayah) if w["start"] < a), None)
    inner = [p for p in pauses if a + EDGE < p < b - EDGE]
    if after is not None:
        i = order.index((after["key"], after["modelWord"]))
        if _recited(_heard(lp, frame, inner[-1] if inner else a, b), order[max(0, i - 3):i], True):
            return True
    if before is not None:
        i = order.index((before["key"], before["modelWord"]))
        return _recited(_heard(lp, frame, a, inner[0] if inner else b), order[i + 1:i + 4], False)
    return False


def _evidence(heard: list[str], whole: bool, outro: bool) -> str | None:
    if len(heard[0]) > MAX_LETTERS:
        return None
    if whole and _takbir(heard[0]):
        return "takbir"
    if whole and outro and any(map(_calls, heard)) and all(len(h) >= TAKBIR_LETTERS and _verse(h) > VERSE for h in heard):
        return "takbir"
    if whole and outro and any(map(_closing, heard)) and all(_verse(h) > VERSE for h in heard):
        return "closing words after the recitation"
    if _not_quran(*heard) and not _mixed(heard[0]):
        return TALK
    return None


def _without(path: list[dict], clean: np.ndarray, frame: float, env, a: float, b: float, quiet: float) -> dict | None:
    """The alignment with a-b silenced, when every word outside it stays as it was. The other
    speech was last heard at `quiet`, before the pause that ends the stretch."""
    inside = lambda w: w["end"] > a + EDGE and w["start"] < b - EDGE
    outside = [w for w in path if _solid(w) and not (w["key"] == CALL and w["start"] >= a) or not inside(w) or w["start"] < a - EDGE and not A.is_formula(w["key"])]
    # a word of the recitation the decoder stretched back over the talk: it starts after it instead
    drawn = next((w for w in path if w not in outside and w["end"] > b + EDGE and not A.is_formula(w["key"])), None)
    again = AP.align_logprobs(clean, frame, env)
    if again["status"] != "aligned" or again.get("ambiguousWith") or not again.get("_path"):
        return None
    new = again["_path"][2]
    same = lambda ws: [(w["key"], w["modelWord"]) for w in new] == [(w["key"], w["modelWord"]) for w in ws]
    if drawn and same([w for w in path if w in outside or w is drawn]):
        outside = [w for w in path if w in outside or w is drawn]
    if not same(outside) \
            or any(y["start"] <= quiet if x is drawn else abs(x["start"] - y["start"]) > KEEP or inside(y)
                   or y["coverage"] < x["coverage"] and not _solid(y) for x, y in zip(outside, new)):
        return None
    # what is left unexplained there belongs to the recitation: the stretch was not all of it
    reach = AP.UNEXPLAINED_WINDOW
    return None if any(s < b + reach and e > a - reach for s, e in _spans(again)) else again


def _response_start(voice, end):
    """After a sustained note, look for the transition to overlapping
    voices. Keep the final pitch period plus the analysis window."""
    start = round(end / T.HOP)
    for i in range(start, min(start + 100, len(voice) - 25)):
        if i >= 20 and np.median(voice[i-20:i]) >= .8 and np.percentile(voice[i:i+25], 90) < .7:
            return round((i + 4) * T.HOP, 3)


def response(result, lp, frame, env, second, audio, letters):
    """A weak closing takbir after an unfinished ayah can be audience
    responses. Require a separate full reading ending at exactly the same
    Quran word, plus two distinct calls in a fresh, unprompted decode."""
    if not result.get("incompleteFormulas") or not result.get("unexplainedSpeech"):
        return None
    path = result["_path"][2]
    body, closing = path[:-2], path[-2:]
    if (len(body) < 8 or any(A.is_formula(w["key"]) or w.get("cut") for w in body)
            or any(w["key"] != "formula:takbir_end" or _solid(w) for w in closing)
            or any(result.get(k) for k in ("ambiguousWith", "hiddenRepeats", "restartSubstitutions",
                                          "absentWords", "compressedWords", "cutWordsNotShown", "recitationSlips"))):
        return None
    last = body[-1]
    end, duration = last["end"], len(audio) / 16000
    if (not _solid(last) or last["coverage"] != 1 or end - last["start"] < 1
            or not 2 <= duration - end <= 8 or any(a <= end for a, _ in _spans(result))
            or last["modelWord"] + 1 >= len(PN.table()["ayahs"][last["key"]])):
        return None
    q = second()
    if q.shape != lp.shape or _heard(q, frame, end + EDGE, duration):
        return None
    other = AP.align_logprobs(q, frame, env)
    pos = lambda w: (w["key"], w["modelWord"])
    if (not other.get("_path") or other.get("ambiguousWith") or other.get("unexplainedSpeech")
            or [pos(w) for w in other["_path"][2]] != list(map(pos, body))):
        return None
    anchor = other["_path"][2][-1]
    if not _solid(anchor) or abs(anchor["end"] - end) > EDGE or abs(anchor["start"] - last["start"]) > KEEP:
        return None
    a = _response_start(T.voicing(audio), end)
    if not a or _heard(lp, frame, end + EDGE, a + PAUSE):
        return None
    calls = letters(audio[round(a * 16000):])
    if (len(calls) < 2 or any(h != A.norm("الله") for h, _, _ in calls)
            or any(y[1] - x[2] < PAUSE for x, y in zip(calls, calls[1:]))
            or any(not any(w["start"] - EDGE <= a + s <= w["end"] + EDGE for _, s, _ in calls)
                   for w in closing)):
        return None
    clean = lp.copy()
    clean[round(a / frame):] = -1e4
    clean[round(a / frame):, 0] = 0
    again = _without(path, clean, frame, env, a, duration, duration)
    if again is None or list(map(pos, again["_path"][2])) != list(map(pos, body)):
        return None
    again["witness"] = {"responseCalls": [round(a + s, 3) for _, s, _ in calls]}
    return again, clean, [(a, duration, "audience response after recitation")]


def leave_out(result: dict, lp: np.ndarray, frame: float, env, second, letters=None) -> tuple[dict, np.ndarray, list] | None:
    """(the alignment without the other speech, the log-probabilities it was read from,
    [(start, end, evidence)]), or None. At each place the shortest stretch that explains
    everything is taken, so a faint word of the recitation beside it is never swallowed."""
    found = []
    for _ in range(3):                       # an intro, one between ayahs, an outro
        path = result["_path"][2]
        doubt = _spans(result) + [(w["start"], w["end"]) for w in result.get("unprovenWords", [])]
        doubt += [(w["start"], w["end"]) for w in path[-1:] if w["key"] == CALL and not w["coverage"]]
        if not path or not doubt or result.get("ambiguousWith"):
            break
        onsets = [t * frame for t, _ in AP.greedy(lp)]
        pauses = [t - 0.04 for s, t in zip(onsets, onsets[1:]) if t - s >= PAUSE]
        surahs = {w["key"].split(":")[0] for w in path}
        for a, b, whole in _stretches(path, onsets, len(lp) * frame):
            if not any(s < b and e > a for s, e in doubt):
                continue
            called = any(w["key"] == CALL and a <= w["start"] < b for w in path)
            if called and result.get("hiddenRepeats"):
                continue                     # a word said again under the call: not to be silenced
            heard = [_heard(m, frame, a, b) for m in (lp, second())]
            why = _evidence(heard, whole, b >= len(lp) * frame)
            if why is None and whole and letters and path[-1]["key"] == CALL and b >= len(lp) * frame:
                # Worshippers call «allah... allah» (10:12): the letter model hears just that, and
                # neither phoneme model hears more than the calls hold. No verse begins so.
                words = [h for h, s, e in letters() if a <= (s + e) / 2]
                if len(words) > 1 and set(words) == {A.norm("الله")} \
                        and all(len(AP.skeleton_of(h)) <= 3 * len(words) for h in heard):
                    why = "calls after the recitation"
            if why is None and whole and letters and _calls(heard[0].replace("ا", "")):
                # «allahu... allahu akbar» on the way to and from a prostration (25:60, 25:61)
                words = [h for h, s, e in letters() if a <= (s + e) / 2 < b]
                if words and words[-1] == A.norm("أكبر") and set(words) == {A.norm("الله"), A.norm("أكبر")}:
                    why = "takbir"
            if why in ("calls after the recitation", "takbir") and _verse_read(heard):
                why = None
            if why == "takbir" and letters and not any("كبر" in AP.skeleton_of(h) for h in heard):
                # «لَاهُ لَكَ» (66:1) is near a takbir, but letter for letter a verse
                if any(len(h) >= UNCLEAR_LETTERS and not _verse(h) for h in heard) \
                        and A.norm("أكبر") not in [h for h, s, e in letters() if a <= (s + e) / 2 < b]:
                    why = None
            edge = a <= 0 or b >= len(lp) * frame
            if why is None and edge and letters and not called \
                    and not any(_solid(w) and w["end"] > a + EDGE and w["start"] < b - EDGE for w in path) \
                    and unclear(heard, [h for h, s, e in letters() if a <= (s + e) / 2 < b], sounding(onsets, a, b), path, a <= 0):
                why = UNCLEAR
            if why == TALK and _surah(heard[1], surahs) or why == "takbir" and any(_surah(h, surahs) for h in heard):
                continue
            if why is None or any(_beside(path, m, frame, a, b, pauses) for m in (lp, second())):
                continue
            clean = lp.copy()
            clean[int(a / frame):int(b / frame)] = -1e4
            clean[int(a / frame):int(b / frame), 0] = 0
            again = _without(path, clean, frame, env, a, b, max((t for t in onsets if t < b), default=a))
            if again is not None:
                # the words beside it keep their own sound
                a = max([a] + [w["end"] for w in again["_path"][2] if w["start"] < a])
                after = next((w for w in again["_path"][2] if w["end"] > b), None)
                if after and after["start"] < b:
                    said = set(_heard(second(), frame, after["start"], b)) & AP.CONSONANTS
                    rows = PN.table()["formulas" if A.is_formula(after["key"]) else "ayahs"][after["key"]]
                    if said - set(PN._collapse(rows[after["modelWord"]]["wasl"])):
                        continue         # still talk there: the word's title would stand over it
                    b = after["start"]
                result, lp = again, clean
                found.append((a, b, why))
                break
        else:
            break
    if not found:
        return None
    result["recoveredBy"] = "aligned without the speech around it"
    return result, lp, found
