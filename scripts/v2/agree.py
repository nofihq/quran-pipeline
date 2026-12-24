"""On a hold, try the second model's reading. If it lost solid words, restore
their frames and decode once more. Neither a splice nor a later copy can supply
a missing occurrence. Judge uncertain runs against the original recordings."""
from __future__ import annotations

import re
from collections import Counter
from difflib import SequenceMatcher
from functools import lru_cache
from itertools import groupby
from typing import Callable, NamedTuple

import numpy as np

import align as A
import align_phone as AP
import phonetic as PH
import phones as PN
import foreign
from foreign import _solid, _takbir, TAKBIR
from reentry import _pos
from turns import BLOCK

MIN_WORDS = 8        # distinct ayah positions heard by another model (engine TRUST_*)
MIN_HEARD = 0.7
LEFT_OUT = 3         # consonants in one stretch: a word the second model was deaf to
LEFT_VOICED = 0.6    # s of unexplained voice left over (real clips at most 0.44)
OWN_CONSONANTS = 0.75
ANSWER_MAX = 6.0     # s: a takbir said again, drawn out
OUTSIDE_MAX = 3.0    # s of wordless sound before the first or after the last word
TAIL_MAX = 1.0       # s of a word dying away before the next, in which no model hears a word
CLOSING_WORDS = 2    # words of a verse's end recovered under another voice
CLOSING_ANCHOR = 3   # words right before them that the main model heard itself
CLOSING_KEEP = 0.25  # s between their starts at different speeds
CLOSING_MOST = 0.6   # of a word's consonants, in order
CLOSING_FULL = 0.8   # ...and at one speed at least this much («ajran» joins its last n to the next word)
SAME_WORDS = 0.75    # likeness of two spellings of the same words (engine WITNESS_MIN_SIMILARITY)
ONE_SOUND = str.maketrans("ظں", "ضن")          # the models write either for one sound
OTHER_WORD = 0.5      # below it a free reading is another word, not this one half heard


class Ears(NamedTuple):
    letter: Callable[[dict], bool]                  # the letter model heard this word at its moment
    restarts: Callable[[dict], int]                 # times the letter model heard the word begin in its span
    free: Callable[[float, float], str]             # the main model's free phonemes between two times
    voiced: Callable[[list[dict], int, int, bool], bool]  # words[i:j] have time and voice, each on its own or together
    follows: Callable[[dict, dict], bool]           # the next word of the Quran
    unexplained: Callable[[float, float], float]    # s of voice between two times, unless it is a takbir
    letters: list | tuple = ()
    main: np.ndarray | None = None
    ending: Callable[[dict], float | None] | None = None   # clip end if a takbir overlaps the final word
    main_frame: float | None = None


def _pairs(ours: list[dict], others: list[dict]) -> list[tuple[int, int]]:
    """(index in ours, index in others) of the same word at the same moment: most of the
    shorter one shared. Each copy of a repeated word answers for one copy only."""
    def shared(w, o):
        return (min(o["end"], w["end"]) - max(o["start"], w["start"])) / \
            max(0.04, min(o["end"] - o["start"], w["end"] - w["start"]))
    near = sorted(((shared(w, o), i, j) for i, w in enumerate(ours) for j, o in enumerate(others)
                   if _pos(o) == _pos(w) and shared(w, o) >= 0.5), reverse=True)
    out, left, right = [], set(), set()
    for _, i, j in near:
        if i not in left and j not in right:
            out.append((i, j))
            left.add(i)
            right.add(j)
    return out


def _heard(w: dict) -> bool:
    return w["support"] == 1 and w["heardRequired"] is not False and w["coverage"] > AP.WEAK_COVERAGE \
        and w["pace"] >= AP.MIN_PACE and not w.get("absenceMargin", -99) >= AP.ABSENCE_MIN


def _matched(w: dict, free: str) -> tuple[int, int, int]:
    """(the word's consonants found in order among the phonemes freely heard in its span,
    consonants it has, consonants heard there)."""
    own = AP.skeleton_of(_row(*_pos(w))["wasl"]) if A.is_formula(w["key"]) else AP.word_skeleton(*_pos(w))
    said = [c for c in free if c in AP.CONSONANTS]
    best = [0] * (len(said) + 1)
    for c in own:
        row = [0]
        for j, d in enumerate(said):
            row.append(best[j] + 1 if c == d else max(row[j], best[j + 1]))
        best = row
    return best[-1], len(own), len(said)


def _spelled(w: dict, free: str) -> bool:
    if A.is_formula(w["key"]):
        return False
    got, own, _ = _matched(w, free)
    return got >= max(2, OWN_CONSONANTS * own)


def _overfull(w: dict, free: str) -> bool:
    """Another word's worth of consonants was heard inside this one: it was stretched over
    speech the second model skipped."""
    if A.is_formula(w["key"]):
        return False
    # a doubled «مّ» held in an echo is heard «منم» with no vowel between: still one letter (101:9)
    wasl = _row(*_pos(w))["wasl"]
    for held in re.finditer(r"([من])\1+", wasl):
        n, m = len(AP.skeleton_of(wasl[:held.start()])), re.search(f"{held[1]}[منں]+{held[1]}", free)
        if m and sum(c in AP.CONSONANTS for c in free[:m.start()]) <= n:
            free = free[:m.start()] + held[1] + free[m.end():]
    _, own, said = _matched(w, free)
    return said - own >= LEFT_OUT


def _row(key, n):
    return PN.table()["formulas" if A.is_formula(key) else "ayahs"][key][n]


def _candidate(first, q, frame, env, main, alt):
    if alt["status"] != "aligned" or not alt.get("_path") or any(alt.get(k) for k in BLOCK):
        return None
    second = alt["_path"][2]
    found = dict(_pairs(first, second))
    if not any(i not in found and _solid(w) for i, w in enumerate(first)):
        return alt
    if main is None or main.shape != q.shape:
        return None
    lent = [w for i, w in enumerate(first) if i not in found and _heard(w)]
    if not lent:
        return None
    mixed = q.copy()
    for w in lent:
        span = slice(round(w["start"] / frame), round(w["end"] / frame))
        mixed[span] = main[span]
    alt = AP.align_logprobs(mixed, frame, env)
    if alt["status"] != "aligned" or not alt.get("_path") or any(alt.get(k) for k in BLOCK):
        return None
    words = alt["_path"][2]
    back = dict(_pairs(words, second))
    # A pair in the originals cannot turn into two copies in the splice.
    added = {i for i, j in _pairs(words, first) if j not in found}
    if len(back) != len(second) or len(set(back) | added) != len(words):
        return None
    # One phrase the two models place at different moments is not two copies.
    copies, ours, theirs = (Counter(map(_pos, x)) for x in (words, first, second))
    if any(n > max(ours[p], theirs[p]) for p, n in copies.items()):
        return None
    alt["_mixed"] = mixed
    return alt


def _contrast(run, sides, q, frame, ears):
    """Canonical required phones against blank, takbir and either neighbour alone.
    Main can be deaf. A positive alternative there is different from silence."""
    def units(k, n):
        return [PN.vocab()[c] for c, kind, _ in AP._units(_row(k, n)) if not kind]

    want = [c for w in run for c in units(*_pos(w))]
    takbir = units(TAKBIR, 0) + units(TAKBIR, 1)
    a, b = run[0]["start"], run[-1]["end"]
    span = slice(round(a / frame), round(b / frame))
    if span.stop <= span.start or _takbir("".join(PN._collapse(ears.free(a, b)))):
        return False
    def score(units):
        return AP._forced_score(q[span], units)

    rivals = [score(units(*_pos(w))) for w in sides if len(run) > 1 or _pos(w) != _pos(run[0])]
    dt = getattr(ears, "main_frame", None) or frame
    main = ears.main[round(a / dt):round(b / dt)]
    return score(want) > max(score([]), score(takbir), *rivals) and \
        AP._forced_score(main, takbir) <= max(AP._forced_score(main, []), AP._forced_score(main, want))


def _begun(w, ears, q, frame):
    """A word broken off before a restart («فَا... كُلُّ مَنْ عَلَيْهَا فَانٍ», 55:26): both phoneme
    models hear the same first half of it, or more, and nothing else."""
    form = "".join(AP.word_form(*_pos(w)))
    said = {"".join(PN._collapse(x)) for x in (ears.free(w["start"], w["end"]), _free(q, frame, w["start"], w["end"]))}
    said = {re.sub(r"(.)\1+", r"\1", x) for x in said}
    return len(said) == 1 and form.startswith(min(said)) and len(min(said)) >= max(3, len(form) / 2)


def _edge_unclear(n, a, b, words, q, frame, ears):
    """The clip's first or last seconds, which no model can read (foreign.unclear)."""
    if q is None or ears.main is None or 0 < n < len(words):
        return False
    b = min(b, len(q) * frame)
    said = [h for h, s, e in ears.letters if a <= (s + e) / 2 < b]
    dt = getattr(ears, "main_frame", None) or frame
    onsets = sorted([t * dt for t, _ in AP.greedy(ears.main)] + [t * frame for t, _ in AP.greedy(q)])
    return foreign.unclear([ears.free(a, b), _free(q, frame, a, b)], said, foreign.sounding(onsets, a, b), words, not n)


def _sounds(row):
    """A word's consonants as the models write them: run on, begun, and stopped at."""
    return [AP.skeleton_of("".join(PN._collapse(row[f]))).translate(ONE_SOUND) for f in ("wasl", "start", "stop")]


@lru_cache(None)
def _all_sounds():
    return frozenset(s for rows in PN.table()["ayahs"].values() for r in rows for s in _sounds(r))


def other_word(said, w, beside):
    """What a model freely heard (`said`, consonants) is another word of the Quran, whole, and no part
    of this one: often the word `beside` it said again. A garbled «تن» for «وَأَنتُمْ» (2:44, cut) is neither."""
    said = said.translate(ONE_SOUND)
    if A.is_formula(w["key"]) or len(said) < 2 or said not in _all_sounds():
        return False
    own = _sounds(_row(*_pos(w)))
    if said not in own and not A.is_formula(beside["key"]) and said in _sounds(_row(*_pos(beside))):
        return True          # «وَسَلِّمُوا۟» again, not «تَسْلِيمًا» (33:56)
    if any(o.startswith(said) or o.endswith(said) for o in own):
        return False
    # one shared letter makes two short words alike («قُلْ» or «لَهُ» and «لَا»)
    return len(own[0]) <= 3 or SequenceMatcher(None, said, own[0], False).ratio() < OTHER_WORD


def _last_word(w, before, ears, q, frame):
    """The clip's last word, cut off or barely heard («ضُرٍّ», both models hear «ظ», 21:84): the
    second model spells it whole, or both hear the same beginning of it, and no other word."""
    if q is None or ears.main is None or A.is_formula(w["key"]) or w.get("cut") or (w["deletionMargin"] or 0) <= 0:
        return False
    a, b = w["start"], w["end"]
    said, other = (AP.skeleton_of(x).translate(ONE_SOUND) for x in (ears.free(a, b), _free(q, frame, a, b)))
    own = "".join(AP.word_skeleton(*_pos(w))).translate(ONE_SOUND)
    return (0 < len(said) <= len(own) and (_spelled(w, _free(q, frame, a, b)) and not other_word(said, w, before) or said == other and own.startswith(said))
            and not any(a <= (s + e) / 2 < b for _, s, e in ears.letters)
            and ears.voiced([before, w], 1, 2, True) and _contrast([w], [before], q, frame, ears))


def _phrase(words, i, j, heard, odd, q, frame, ears):
    """A disputed short insertion must continue an anchored line or repeat it."""
    run = words[i:j]
    sides = words[max(0, i - 1):i] + words[j:j + 1]
    follows = ears.follows
    if q is None or ears.main is None or not all(map(follows, run, run[1:])):
        return False
    left = i > 0 and follows(words[i - 1], run[0])
    right = j < len(words) and follows(run[-1], words[j])
    # Only the next or preceding straight pass can witness a turn.
    ids = list(map(_pos, words))
    turn = [0]
    for x, y in zip(words, words[1:]):
        turn.append(turn[-1] + int(not follows(x, y)))
    copies = [k for k in range(len(words)) if ids[k:k + len(run)] == ids[i:j] and any(heard[k:k + len(run)])
              and abs(turn[k] - turn[i]) == 1]
    if left and not right and len(run) == 1 and j < len(words) and _begun(run[0], ears, q, frame):
        run[0]["begun"] = True           # not the whole verse: no ayah marker
        return True
    if not (left and (right or j == len(words)) or copies):
        return False
    # The main and letter models agree with each other, not with this text: other words.
    said = AP.skeleton_of(ears.free(run[0]["start"], run[-1]["end"]))
    letters = "".join(PH.skeleton(h) for h, s, e in ears.letters if run[0]["start"] <= (s + e) / 2 < run[-1]["end"])
    text = "".join("".join(AP.word_skeleton(*_pos(w))) for w in run)
    like = lambda x, y: SequenceMatcher(None, x, y, False).ratio()
    if len(said) >= LEFT_OUT and like(said, letters) > max(SAME_WORDS, like(said, text)):
        return False
    weak = shared = 0
    for n, w in enumerate(run):
        a, b = w["start"], w["end"]
        free = ears.free(a, b)
        if not any(s < b and t > a and ears.unexplained(max(s, a), min(t, b)) >= min(LEFT_VOICED, (b - a) / 2)
                   for s, t in odd) \
                or not AP.skeleton_of(free):
            return False
        heard_here = _free(q, frame, a, b)
        skeleton = AP.word_skeleton(*_pos(w))
        common = set(skeleton) & set(free) & set(heard_here)
        shared += len(common)
        if not (_spelled(w, heard_here) and w["deletionMargin"] > 0):
            weak += 1
            # One mumbled interior word with an onset in both streams and
            # a clear copy. At a clip end insist on two phones and a gain.
            if not (skeleton and skeleton[0] in common
                    and any(heard[k + n] for k in copies)
                    or j == len(words) and _matched(w, heard_here)[0] >= 2 and w["deletionMargin"] > 0):
                return False
    return shared > 0 and weak < len(run) and weak <= 1 and _contrast(run, sides, q, frame, ears)


def _free(q, frame, a, b):
    inv = AP._inverse()
    return "".join(inv[k] for t, k in AP.greedy(q) if a <= t * frame < b)


def _opening(words, heard, odd, q, frame):
    key = words[0]["key"]
    if key not in A.FORMULAS_BEFORE or q is None:
        return 0
    n = len(PN.table()["formulas"][key])
    run = words[:n]
    if list(map(_pos, run)) != [(key, i) for i in range(n)] or sum(heard[:n]) < 2:
        return 0
    for w in run:
        a, b = w["start"], w["end"]
        got, own, _ = _matched(w, _free(q, frame, a, b))
        if w.get("cut") or got < OWN_CONSONANTS * own or w["deletionMargin"] < AP.MIN_DELETION_MARGIN \
                or not any(s < b and t > a for s, t in odd):
            return 0
    return n


def _split(words, ears, q, frame):
    """Count fresh attacks across a run of the same word, including its gaps.
    A single initial is usable only between clear starts and after a full restart."""
    out = []
    for i, w in enumerate(words):
        if ears.restarts(w) <= 1:
            out.append(w)
            continue
        if not ears.letters or A.is_formula(w["key"]) or w.get("cut") or not _solid(w) \
                or len(PN.table()["ayahs"][w["key"]]) == 1:       # a split would repeat a whole verse
            return None
        same = i + 1 < len(words) and _pos(words[i + 1]) == _pos(w)
        end = words[i + 1]["start"] if same else w["end"]
        prefix = PH.skeleton(_row(*_pos(w))["text"])[:2]
        hits = [(a, PH.skeleton(h)) for h, a, _ in ears.letters if w["start"] - 0.1 <= a < end]
        if len(set(prefix)) < 2 or not hits or not hits[0][1].startswith(prefix):
            return None
        starts = [w["start"]]
        attack = None
        for a, h in hits[1:]:
            onset = AP.skeleton_of(ears.free(a - PH.PAUSE, a + PH.PAUSE))
            if not h.startswith(prefix) and not (same and len(starts) > 1 and h == prefix[0]
                                                 and onset == attack and ears.restarts(words[i + 1]) == 1):
                return None
            if a - starts[-1] < LEFT_VOICED or end - a < LEFT_VOICED \
                    or not onset or _free(q, frame, a - PH.PAUSE, a) \
                    or not set(_free(q, frame, a, a + LEFT_VOICED)).intersection(AP.word_form(*_pos(w))):
                return None
            attack = onset
            starts.append(a)
        pieces = [dict(w, start=a, end=b) for a, b in zip(starts, starts[1:] + [end])]
        if not ears.voiced(words[:i] + pieces + words[i + 1:], i, i + len(pieces), True):
            return None
        out.extend(pieces)
    return out


def second_reading(main: dict, q, frame: float, env, ears: Ears, longest: int, *, original=None) -> dict | None:
    if main["status"] != "aligned" or not main.get("_path"):
        return None
    first = main["_path"][2]
    if original is None:
        original = AP.align_logprobs(q, frame, env)
    alt = _candidate(first, q, frame, env, ears.main, original)
    if not alt:
        return None
    return assess(main, alt, q, frame, ears, longest)


def _shared_restart(words, heard, ears, q, frame):
    """The next ayah starts with the same word as the one just finished.
    A long final consonant can be assigned to a fictitious second start.
    Only join it when all three free readings have one attack and the
    reciter resumes a line already recited in this clip."""
    for i in range(1, len(words) - 2):
        prev, x, y, nxt = words[i - 1:i + 3]
        if (heard[i + 1] or not heard[i] or x["modelWord"] or y["modelWord"]
                or x["key"] == y["key"] or prev["key"] != y["key"]
                or not ears.follows(prev, x) or not ears.follows(y, nxt)
                or not any(_pos(v) == _pos(y) for v in words[:i])
                or any(A.is_formula(v["key"]) or v.get("cut") for v in (x, y))
                or not _solid(x) or y["start"] - x["end"] > 0.12):
            continue
        text = A.norm(_row(*_pos(y))["text"])
        if A.norm(_row(*_pos(x))["text"]) != text or AP.word_form(*_pos(x)) != AP.word_form(*_pos(y)):
            continue
        a, b = x["start"], y["end"]
        letters = [h for h, t, u in ears.letters if a <= (t + u) / 2 < b]
        skeleton = "".join(AP.word_skeleton(*_pos(y)))
        if (letters != [text] or len(set(skeleton)) < 2 or q is None
                or not ears.voiced(words, i, i + 2, True)):
            return False
        for free in (ears.free, lambda s, t: _free(q, frame, s, t)):
            if (AP.skeleton_of(free(a, b)) != skeleton
                    or AP.skeleton_of(free(y["start"], b)) != skeleton[-1]):
                return False
        return i
    return None


def _answered(before, after, a, b, q, frame, ears):
    """The takbir said again before the verse starts (a congregation, a caller, an echo): the
    letter model hears a takbir there, the main model only parts of one, the second no recitation."""
    if after is None or before["key"] != TAKBIR or _pos(before)[1] + 1 != len(PN.table()["formulas"][TAKBIR]) \
            or A.is_formula(after["key"]) or after["modelWord"] or b - a > ANSWER_MAX \
            or q is None or _free(q, frame, a, b) or ears.unexplained(a, b) \
            or not (said := [h for h, s, e in ears.letters if a <= (s + e) / 2 < b]) \
            or not PH.skeleton(said[-1]).endswith("ر"):       # «... akbar», no word of the verse after it
        return False
    # from the tail of the one just said to the end of this one
    takbir = iter(2 * "".join(AP.skeleton_of(r["wasl"]) for r in PN.table()["formulas"][TAKBIR]))
    return all(c in takbir for c in AP.skeleton_of(ears.free(a, b)))


def closing(main, readings):
    """The verse's last words, which the main model lost under another voice (a takbir over
    «وَأَجْرًا عَظِيمًا»): how many. The second model places them at the same moment at every
    speed, and hears them freely: most of each at two speeds, all of it at one. Of 56 real endings
    with the last words cut out and a takbir laid over, none were claimed (22 Dec 2026)."""
    if len(readings) < 3 or main.get("status") != "aligned" or not main.get("_path") or not main.get("unexplainedSpeech") \
            or any(r.get("status") != "aligned" or not r.get("_path") or r.get("cutWordsNotShown")
                   or any(r.get(k) for k in BLOCK) for r, _, _ in readings):
        return 0
    first, paths = main["_path"][2], [r["_path"][2] for r, _, _ in readings]
    words, n = paths[0], len(first)
    more = len(words) - n
    if not (n >= MIN_WORDS and 1 <= more <= CLOSING_WORDS and all(_heard(w) for w in first[-CLOSING_ANCHOR:])) \
            or any(list(map(_pos, p)) != list(map(_pos, words)) for p in paths) \
            or sorted(_pairs(words, first)) != [(i, i) for i in range(n)]:
        return 0
    last = words[-1]
    line = words[n - CLOSING_ANCHOR:]
    if any(A.is_formula(w["key"]) or w["key"] != last["key"] for w in line) \
            or [w["modelWord"] for w in line] != list(range(line[0]["modelWord"], last["modelWord"] + 1)) \
            or last["modelWord"] + 1 != len(PN.table()["ayahs"][last["key"]]):
        return 0
    takbir = set("".join(AP.skeleton_of(r["wasl"]) for r in PN.table()["formulas"][TAKBIR]))
    for i in range(n, len(words)):
        if any(abs(p[i]["start"] - words[i]["start"]) > CLOSING_KEEP or not p[i]["deletionMargin"] > 0 for p in paths) \
                or words[i].get("cut") or sum(p[i].get("cut") is None and p[i]["support"] == 1 for p in paths) < 2:
            return 0
        share = []
        for p, (_, q, step) in zip(paths, readings):
            free = _free(q, step, p[i]["start"] - step, p[i]["end"] + step)
            got, own, _ = _matched(p[i], free)
            # «akbar» itself holds every consonant of «كَبِيرٌ»: a letter it lacks must be heard
            mark = set(AP.word_skeleton(*_pos(p[i]))) & set(free) - takbir
            share.append(got / own if own >= 2 and mark else 0)
        if sum(s >= CLOSING_MOST for s in share) < 2 or max(share) < CLOSING_FULL:
            return 0
    return more


def assess(main, alt, q, frame, ears, longest, confirmed=frozenset(), shared_opening=False):
    """Apply the same occurrence, context and unexplained-speech gates to every retry."""
    first = main["_path"][2]
    words = alt["_path"][2]
    pair = dict(_pairs(words, first))
    if shared_opening:
        # Same sound, two possible verse positions. Never consume it twice.
        if 0 in pair or 0 in pair.values():
            return None
        pair[0] = 0
    if any(_solid(w) and i not in pair.values() for i, w in enumerate(first)):
        return None
    odd = [tuple(map(float, s.split()[0].split("-"))) for s in main.get("unexplainedSpeech", [])]
    twins = [first[pair[i]] if i in pair else None for i in range(len(words))]
    next_to = lambda i: words[min(1, len(words) - 1) if i == 0 else i - 1]
    def placed(i, w):
        """By more than one speed, or by its consonants. At the clip's edge «رَّحْمَـٰن» said again also
        holds every consonant of «رَّحِيم»."""
        free = ears.free(w["start"], w["end"])
        return (i in confirmed or _spelled(w, free)) \
            and not (twins[i] is None and i in (0, len(words) - 1) and other_word(AP.skeleton_of(free), w, next_to(i)))
    heard = [t is not None and _heard(t) or ears.letter(w) or placed(i, w)
             for i, (w, t) in enumerate(zip(words, twins))]
    positions = {_pos(w) for w in words if not A.is_formula(w["key"])}
    certain = {_pos(w) for w, h in zip(words, heard) if h} & positions
    # A certain passage. Words said again count once, unless enough was heard without that.
    if len(certain) < max(MIN_WORDS, MIN_HEARD * len(positions)) and sum(heard) < max(MIN_WORDS, MIN_HEARD * len(words)):
        return None
    recovered = set()
    opening = _opening(words, heard, odd, q, frame)
    for known, group in groupby(range(opening, len(words)), key=heard.__getitem__):
        if known:
            continue
        indices = list(group)
        i, j = indices[0], indices[-1] + 1
        run = words[i:j]
        line = words[max(0, i - 1):j + 1]
        sides = {words[k]["key"] for k in (i - 1, j) if 0 <= k < len(words)}
        straight = all(map(ears.follows, line, line[1:]))
        alone = twins[i:j].count(None)
        edge = i == 0 or j == len(words)
        if edge and straight and not alone and len(run) == 1:
            continue        # the clip's own first or last word: both readings place it
        if edge and len(run) == 1 and other_word(AP.skeleton_of(ears.free(run[0]["start"], run[0]["end"])), run[0], next_to(i)):
            return None
        if j == len(words) and i and straight and len(run) == 1 and _last_word(run[0], words[i - 1], ears, q, frame):
            continue
        if len(run) > longest or any(
                not w["support"] or A.is_formula(w["key"]) or w["key"] not in sides for w in run):
            return None
        # A left-out phrase: the main model fits better without two of the words, and the
        # second does not hear them clearly either.
        clear = lambda w: q is not None and "_mixed" not in alt and (w["deletionMargin"] or 0) >= AP.MIN_DELETION_MARGIN \
            and _spelled(w, _free(q, frame, w["start"], w["end"]))
        if sum(t is not None and t.get("absenceMargin", -99) >= AP.ABSENCE_MIN and not clear(w)
               for t, w in zip(twins[i:j], run)) > 1:
            return None
        ordinary = not edge and (not alone or straight and alone == 1)
        # A swallowed word («'ala» in 2:45) may borrow its neighbours' time.
        if ordinary and not ears.voiced(words, i, j, False):
            return None
        if not ordinary:
            if not ears.voiced(words, i, j, True) or not _phrase(words, i, j, heard, odd, q, frame, ears):
                return None
            recovered.add(run[-1]["end"])

    # A word of a verse only the main model heard would go missing, unless this reading has a
    # word of its own there: then the two disagree on which, judged below.
    if any(i not in pair.values() and not A.is_formula(w["key"]) and _heard(w)
           and not any(v["start"] <= (w["start"] + w["end"]) / 2 < v["end"] for j, v in enumerate(words) if j not in pair)
           for i, w in enumerate(first)):
        return None
    expanded = _split(words, ears, q, frame)
    if not expanded:
        return None
    edges = [(0.0, expanded[0]["start"])] + [(x["end"], y["start"]) for x, y in zip(expanded, expanded[1:])]
    last = expanded[-1]
    edges.append((last["end"], 1e9))
    for n, (a, b) in enumerate(edges):
        if b - a > 0.2 and sum(c in AP.CONSONANTS for c in ears.free(a, b)) >= LEFT_OUT \
                and not (0 < n < len(expanded) and _answered(expanded[n - 1], expanded[n], a, b, q, frame, ears)):
            if not _edge_unclear(n, a, b, expanded, q, frame, ears):
                return None
            continue
        if not any(a < t and b > s and ears.unexplained(max(a, s), min(b, t)) > LEFT_VOICED for s, t in odd):
            continue
        # Sound beside the recitation in which neither the second model nor the letter
        # model hears a thing (a creator's outro after 93:11, a caller's hum): not words.
        if (not n or b == 1e9) and q is not None and not _free(q, frame, a, b) \
                and not any(a <= (x + y) / 2 < b for _, x, y in ears.letters) \
                and sum(ears.unexplained(max(a, s), min(b, t)) for s, t in odd if a < t and b > s) <= OUTSIDE_MAX:
            continue
        # Between two words the first can die away in the hall («ٱللَّهِ» drawn out, 66:8): no model hears
        # a thing. Where the verse just goes on, a vowel may be carried and the next word begun early:
        # its first consonant, with no vowel yet («لَا» would be a word of its own).
        if 0 < n < len(expanded) and b - a <= TAIL_MAX and q is not None and not any(x < b and y > a for _, x, y in ears.letters):
            free, other = ears.free(a, b), _free(q, frame, a, b)
            if not free + other or ears.follows(expanded[n - 1], expanded[n]) \
                    and not any(c in AP.CONSONANTS for c in free[:-1] + other):
                continue
        # Only a verified phrase may end in a carried vowel or overlapping
        # takbir. Never excuse leftover consonants or another letter onset.
        sounds = ears.free(a, b)
        # so may a takbir before the verse, said again by a second voice (22:78)
        called = 0 < n < len(expanded) and expanded[n - 1]["key"] == TAKBIR and heard[n - 1]
        if _edge_unclear(n, a, b, expanded, q, frame, ears):
            continue
        if a not in recovered and not (called and len(expanded) == len(words)) or not sounds or AP.skeleton_of(sounds + _free(q, frame, a, b)) \
                or any(a <= x < b for _, x, _ in ears.letters):
            return None
        if b < 1e9:
            if b - a > 1.0 or sounds[-1] not in "اۦۥ":
                return None
        else:
            if last.get("cut") or last["modelWord"] + 1 != len(PN.table()["ayahs"][last["key"]]):
                return None
            end = ears.ending and ears.ending(last)
            if not end:
                return None
            alt["_repairs"] = [(a, end, "overlapping takbir after the verse", None)]
    if any(_overfull(w, "".join(PN._collapse(ears.free(w["start"], w["end"])))) for w in expanded):
        return None
    if len(expanded) != len(words):
        if alt.get("cutWordsNotShown") or any(A.is_formula(w["key"]) for w in words):
            return None
        # Keep the acoustic path and its self-check together. These are
        # display subdivisions, separately certified by the onset test.
        alt["_phoneWords"], alt["words"] = alt["words"], AP.to_corpus_words(expanded)
    starts = {w["start"] for w in words}
    missing = [{k: w[k] for k in ("key", "modelWord", "start")} for w, h in zip(words, heard) if not h]
    alt["witness"] = {"secondReading": {
        "heard": sum(heard), "words": len(words), "distinct": len(certain), "unheardByOthers": missing,
        "extraStarts": [w["start"] for w in expanded if w["start"] not in starts]}}
    if len(expanded) == len(words):
        shared = _shared_restart(words, heard, ears, q, frame)
        if shared is False:
            return None
        if shared is not None:
            x, y = words[shared:shared + 2]
            merged = dict(x, key=y["key"], end=y["end"])
            alt["words"] = AP.to_corpus_words(words[:shared] + [merged] + words[shared + 2:])
            alt["witness"]["singleRestart"] = {"key": y["key"], "start": x["start"], "end": y["end"]}
    begun = {(_pos(w), w["start"]) for w in words if w.get("begun")}
    for w in alt["words"]:
        if (_pos(w), w["start"]) in begun:
            w["begun"] = True
    alt["unprovenWords"] = []
    alt["recoveredBy"] = "second reading with main frames" if "_mixed" in alt else "second reading"
    return alt
