#!/usr/bin/env python3
"""One-model recognition and alignment on muaalem phonemes.

The same acoustic model (obadx/muaalem-model-v3_2, a Quran-recitation phoneme
CTC) identifies the passage and times the canonical words:

  1. Greedy phonemes -> consonant skeleton -> diagonal k-gram votes over the
     whole-Quran skeleton (models/quran-phones) -> candidate ayah regions.
  2. For each region, the repeat-aware Viterbi of align.py runs over a lattice
     of canonical phoneme units (wasl/start/stop forms merged, phoneme runs
     collapsed), with the optional formulas before and after. The best region wins.

Unlike the letter model, this model emits every copy of a repeated phrase, so
repeats are found by the decoder itself rather than by recovery passes.
"""
from __future__ import annotations

import re
import sys
from collections import Counter, defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import align as A  # noqa: E402
import phonetic as PH  # noqa: E402
import phones as PN  # noqa: E402

NEG = A.NEG
# Path penalties in nats for 40 ms phoneme frames (see align.py for meanings).
PARAMS = {"P_START": -4.0, "P_END": -4.0, "P_REPEAT": -8.0, "P_INS": -4.0, "GARBAGE": -2.5,
          "IBTIDA_BONUS": 1.0, "P_PARTIAL": -4.0,
          "PARTIAL_MIN_UNITS": 3, "FREE_AYAH_EDGES": 1, "REPEAT_SCOPE": 1, "FORMULA_EDGES": 1}
SKIP = {0: -2.5, 1: 0.0, 2: -0.5}   # required unit / start-or-stop variant unit / unit a variant drops
RUN_BLANK = -1.0                    # blank frame inside a collapsed phoneme run (madd, gemination)
CONSONANTS = set("ءبتثجحخدذرزسشصضطظعغفقكلمنهوي") | {"ں"}
K = 6                               # skeleton k-gram length for passage search


def _skel_char(ch: str) -> str:
    ch = {"ں": "ن"}.get(ch, ch)
    return ch if ch in CONSONANTS else ""


def skeleton_of(phonemes: str) -> str:
    s = "".join(_skel_char(c) for c in phonemes)
    return re.sub(r"(.)\1+", r"\1", s)


@lru_cache(None)
def quran_stream():
    """Whole-Quran consonant skeleton (connected forms) with the (key, word) of
    every character, and its K-gram index."""
    chars, owner = [], []
    for key, rows in PN.table()["ayahs"].items():
        for w, r in enumerate(rows):
            for ch in skeleton_of(r["wasl"]):
                if chars and chars[-1] == ch:
                    continue
                chars.append(ch)
                owner.append((key, w))
    text = "".join(chars)
    index = defaultdict(list)
    for i in range(len(text) - K + 1):
        index[text[i:i + K]].append(i)
    order = list(PN.table()["ayahs"])
    return text, owner, index, order


def find_regions(heard: str, candidates: int = 3, margin_ayahs: int = 1) -> list[list[str]]:
    text, owner, index, order = quran_stream()
    votes, hits = defaultdict(float), []
    for i in range(len(heard) - K + 1):
        positions = index.get(heard[i:i + K], ())
        if not positions or len(positions) > 200:
            continue
        weight = 1.0 / len(positions)
        for p in positions:
            hits.append((p, i))
            votes[(p - i) // 40] += weight
    if not hits:
        return []
    ayahs_in = defaultdict(int)
    for k in order:
        ayahs_in[k.split(":")[0]] += 1

    def smoothed(d):
        return votes[d] + 0.5 * (votes.get(d - 1, 0) + votes.get(d + 1, 0))
    regions = []
    for best in sorted(votes, key=smoothed, reverse=True):
        core = [p for p, i in hits if abs((p - i) // 40 - best) <= 1]
        surah = Counter(owner[p][0].split(":")[0] for p in core).most_common(1)[0][0]
        core = [p for p in core if owner[p][0].split(":")[0] == surah]
        lo, hi = min(core), max(core)
        near = [(p, i) for p, i in hits if lo - 150 <= p <= hi + 150 and owner[p][0].split(":")[0] == surah]
        (p_lo, i_lo), (p_hi, i_hi) = min(near), max(near)
        # Cover as much canonical text as there is heard speech before the first
        # and after the last matching gram (garbled openings of short ayahs match nothing).
        p_lo = max(0, p_lo - int(1.3 * i_lo) - K)
        p_hi = min(len(owner) - 1, p_hi + int(1.3 * (len(heard) - i_hi)) + K)
        while owner[p_lo][0].split(":")[0] != surah:
            p_lo += 1
        while owner[p_hi][0].split(":")[0] != surah:
            p_hi -= 1
        a0, a1 = (int(owner[x][0].split(":")[1]) for x in (p_lo, p_hi))
        region = [f"{surah}:{a}" for a in range(max(1, a0 - margin_ayahs), min(ayahs_in[surah], a1 + margin_ayahs) + 1)]
        if not any(set(region) & set(r) for r in regions):
            regions.append(region)
        if len(regions) == candidates:
            break
    return regions


# Fuzzy passage search. Under heavy echo or effects the phoneme model hears sound-
# alike consonants (ليته as ليده, كانت as كادل), so no exact K-gram of a clean
# recitation may match (69:27-31: 0 of 58), and a phrase said many times (17:32's
# opening said 13 times) outvotes nothing. Short windows of the heard skeleton are
# matched locally (Smith-Waterman) against the whole Quran, sound-alike letters
# scoring half, and every window votes for the ayah it matches best: each repeat
# votes for the same ayah again. The result is one more candidate for the decoder;
# the decoder's score and every proof gate decide as before.
SOUND_ALIKE = ("تدط", "ثذظزسصش", "قكغخج", "حهعء", "بمفو", "لنر")
FUZZY_WINDOW, FUZZY_STRIDE = 14, 3
FUZZY_MATCH, FUZZY_NEAR, FUZZY_MISS, FUZZY_GAP = 2.0, 1.0, -1.5, -1.0
FUZZY_FLOOR = FUZZY_WINDOW * FUZZY_MATCH / 2     # a window matching half as well as perfectly votes nothing


@lru_cache(None)
def _fuzzy_text():
    text = quran_stream()[0]
    cls = {c: i for i, g in enumerate(SOUND_ALIKE) for c in g}
    return (np.array([ord(c) for c in text]), np.array([cls.get(c, 100 + ord(c)) for c in text]), cls)


def _local_best(seq: str) -> tuple[int, float]:
    """End position in the Quran stream of the best local alignment of `seq`, and its score."""
    code, klass, cls = _fuzzy_text()
    prev, best = np.zeros(len(code)), np.zeros(len(code))
    ramp = np.arange(len(code)) * FUZZY_GAP
    for ch in seq:
        s = np.where(code == ord(ch), FUZZY_MATCH, np.where(klass == cls.get(ch, -1), FUZZY_NEAR, FUZZY_MISS))
        e = np.maximum(0.0, np.maximum(np.concatenate(([0.0], prev[:-1])) + s, prev + FUZZY_GAP))
        h = ramp + np.maximum.accumulate(e - ramp)     # gaps in the canonical text, along the row
        np.maximum(best, h, out=best)
        prev = h
    j = int(best.argmax())
    return j, float(best[j])


FUZZY_BATCH = 48      # windows per device pass (~48 x 330k float32 per tensor)


@lru_cache(None)
def _fuzzy_device():
    import torch
    dev = PH.device()
    if dev == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("QP_PHONETIC_DEVICE=cuda but CUDA is unavailable (no automatic CPU fallback)")
    code, klass, _ = _fuzzy_text()
    n = len(code)
    return dev, torch.as_tensor(code, device=dev), torch.as_tensor(klass, device=dev), \
        torch.arange(n, device=dev, dtype=torch.float32) * FUZZY_GAP


def _local_best_many(seqs: list[str]) -> list[tuple[int, float]]:
    """_local_best for many windows at once on the phonetic model's device. Scores
    are multiples of 0.5, so float32 is exact and the result equals _local_best."""
    import torch
    dev, code, klass, ramp = _fuzzy_device()
    cls = _fuzzy_text()[2]
    rows: dict[str, object] = {}
    def row(ch):
        if ch not in rows:
            rows[ch] = torch.where(code == ord(ch), FUZZY_MATCH,
                                   torch.where(klass == cls.get(ch, -1), FUZZY_NEAR, FUZZY_MISS)).float()
        return rows[ch]
    out = []
    with torch.no_grad():
        for b in range(0, len(seqs), FUZZY_BATCH):
            group = seqs[b:b + FUZZY_BATCH]
            width = max(len(s) for s in group)
            prev = torch.zeros((len(group), len(code)), device=dev)
            best = torch.zeros_like(prev)
            for t in range(width):
                live = torch.tensor([t < len(s) for s in group], device=dev)
                s = torch.stack([row(x[t]) if t < len(x) else row(x[-1]) for x in group])
                shifted = torch.nn.functional.pad(prev[:, :-1], (1, 0))
                e = torch.clamp(torch.maximum(shifted + s, prev + FUZZY_GAP), min=0.0)
                h = ramp + torch.cummax(e - ramp, dim=1).values
                h = torch.where(live[:, None], h, prev)
                torch.maximum(best, h, out=best)
                prev = h
            j = best.argmax(dim=1)
            sc = best.gather(1, j[:, None])[:, 0]
            out += list(zip(j.tolist(), sc.tolist()))
    return out


# Retry work belongs to one input. Keep only CPU data, never the DP tables.
_searches = ContextVar("phone_searches", default=None)


@contextmanager
def reuse_searches():
    token = _searches.set(({}, {}))
    try:
        yield
    finally:
        _searches.reset(token)


def _window_scores(seqs):
    # Changing a few frames can change the region. Reuse only exact windows,
    # then restore every occurrence in order (even repeated windows vote).
    cache = _searches.get()
    scores = cache[0] if cache is not None else {}
    missing = list(dict.fromkeys(s for s in seqs if s not in scores))
    if missing:
        scores.update(zip(missing, _local_best_many(missing)))
    return [scores[s] for s in seqs]


def fuzzy_region(heard: str, margin_ayahs: int = 1) -> list[str]:
    """The ayah range the windows of `heard` vote for (see SOUND_ALIKE), or []."""
    text, owner, _, order = quran_stream()
    starts = list(range(0, max(1, len(heard) - FUZZY_WINDOW + 1), FUZZY_STRIDE))
    hits = []
    for a, (j, score) in zip(starts, _window_scores([heard[a:a + FUZZY_WINDOW] for a in starts])):
        if score > FUZZY_FLOOR:
            hits.append((j, a, score - FUZZY_FLOOR))
    if not hits:
        return []
    votes = defaultdict(float)
    for j, _, w in hits:
        votes[owner[j][0]] += w
    top = max(votes, key=votes.get)
    surah, n = top.split(":")[0], int(top.split(":")[1])
    near = [(j, a) for j, a, _ in hits if owner[j][0].split(":")[0] == surah
            and abs(int(owner[j][0].split(":")[1]) - n) <= 8]
    (j_lo, a_lo), (j_hi, a_hi) = min(near), max(near)
    p_lo = max(0, j_lo - FUZZY_WINDOW - int(1.3 * a_lo))
    p_hi = min(len(owner) - 1, j_hi + int(1.3 * (len(heard) - a_hi - FUZZY_WINDOW)) + K)
    while owner[p_lo][0].split(":")[0] != surah:
        p_lo += 1
    while owner[p_hi][0].split(":")[0] != surah:
        p_hi -= 1
    a0, a1 = (int(owner[x][0].split(":")[1]) for x in (p_lo, p_hi))
    last = sum(1 for k in order if k.split(":")[0] == surah)
    return [f"{surah}:{a}" for a in range(max(1, a0 - margin_ayahs), min(last, a1 + margin_ayahs) + 1)]


@lru_cache(None)
def _stop_after() -> dict[str, list[bool]]:
    """Per phonetizer word: True where recitation may properly restart (ayah
    start or after a permitted stop mark in the display text)."""
    corpus = A.assets()[2]
    out = {}
    for key, rows in PN.table()["ayahs"].items():
        words = corpus[key]["words"]
        cmap = PN.corpus_map(key)
        flags = []
        for w in range(len(rows)):
            c = cmap[w][0]
            flags.append(c == 0 or any(ch in A.STOP_MARKS for ch in words[c - 1]["arabic"]))
        out[key] = flags
    return out


PRAYER_AMIN = "formula:amin"
REPEATED_FORMULA = "formula:takbir"


def _prayer(region: list[str]) -> bool:
    """Every passage outside al-Fatiha may follow it in a prayer."""
    return all(k.split(":")[0] != "1" for k in region)


def _leads(ayah: str, region: list[str]) -> str | bool:
    """The last ayah of a surah may stand in front of the region that opens the next one."""
    return region[0] == f"{int(ayah.split(':')[0]) + 1}:1" and ayah


class PhoneLattice:
    """Canonical phoneme units of a region; one arc per unit."""

    def __init__(self, keys: list[str], params: dict | None = None, formulas: bool = True, prayer: bool = False):
        vocab = PN.vocab()
        V = len(vocab)
        tab = PN.table()
        before = A.formulas_before(keys) if formulas else []
        # A prayer recording: the imam ends al-Fatiha, Āmīn is said, and the passage
        # follows (2:54 and 19:1 in creator posts; Astra heard the congregation's Āmīn).
        # Only on request: the decoder's search is approximate, and a larger lattice
        # changed interior decisions elsewhere (r23: three deleted words passed).
        # 1:7 and Āmīn are chained in front of the passage, so the path may run
        # 1:7 -> Āmīn -> the passage, or open on Āmīn. A clip that never reaches Āmīn
        # gains nothing: 1:7 straight into another surah is an unrecited gap
        # (present.runs), and Āmīn's placement is checked on the decoded path.
        # Or a surah's last ayah, in front of the next surah (`prayer` names that ayah).
        middle = ([prayer] if isinstance(prayer, str) else ["1:7", PRAYER_AMIN] if prayer else []) + list(keys)
        keys = before + middle + (A.formulas_after(keys) if formulas else [])
        self.words, cls, cost, word_of, required, unit_kind = [], [], [], [], [], []
        for key in keys:
            rows = tab["formulas"][key] if A.is_formula(key) else tab["ayahs"][key]
            for w, r in enumerate(rows):
                a = len(cls)
                for ch, kind, run in _units(r):
                    # A run (a geminate or long sound the model may hold as blank) is
                    # its phoneme heard at least once, then an optional continuation
                    # that may absorb blank frames. A run never stands on blank alone.
                    for c, k in ([(vocab[ch], kind), (vocab[ch] + V, 1)] if run else [(vocab[ch], kind)]):
                        cls.append(c)
                        cost.append(SKIP[k])
                        required.append(k == 0)
                        unit_kind.append(k)
                        word_of.append(len(self.words))
                self.words.append((key, w, a, len(cls)))
        self.C, self.prayer = len(cls), prayer
        self.required = np.array(required)
        self.unit_kind = np.array(unit_kind)   # 0 required, 1 variant-only, 2 dropped by a variant
        inv = {i: p for p, i in vocab.items()}
        self.consonant = np.array([inv[c % V] in CONSONANTS for c in cls])
        self.cum = np.r_[0.0, np.cumsum(cost)]
        self.end = np.arange(1, self.C + 1)
        self.start = np.arange(self.C)
        self.cls = np.array(cls)
        self.word = np.array(word_of)
        self.A = self.C
        self.groups = np.arange(self.C)
        self.sizes = np.ones(self.C, int)
        self.group_bound = self.end
        self.word_start = np.array([w[2] for w in self.words])
        self.word_end = np.array([w[3] for w in self.words])
        self.start_word = {int(b): i for i, b in enumerate(self.word_start)}
        stops = _stop_after()
        self.ibtida = np.array([not A.is_formula(k) and stops[k][w] for k, w, *_ in self.words])
        self.kind = np.array([0 if not A.is_formula(k) else 1 if k in A.FORMULAS_BEFORE else 2 for k, *_ in self.words])
        first = [i for i, (k, w, *_) in enumerate(self.words) if w == 0]
        last = [i for i in range(len(self.words)) if i + 1 == len(self.words) or self.words[i + 1][1] == 0]
        self.formula_first = np.array([i for i in first if self.kind[i]], int)
        self.before_last = np.array([i for i in last if self.kind[i] == 1], int)
        self.after_first = np.array([i for i in first if self.kind[i] == 2], int)
        self.after_last = np.array([i for i in last if self.kind[i] == 2], int)
        self.params = {**PARAMS, **(params or {})}
        self.free_start = [i for i, (k, w, *_) in enumerate(self.words) if prayer and k == PRAYER_AMIN and w == 0]
        # Āmīn leads into the first word of any of the passage's ayahs (the region
        # has margin ayahs around the one recited), as an opening takbir does.
        into = np.array([k in middle[2:] and w == 0 for k, w, *_ in self.words])
        self.bridge = [(i, into) for i, (k, w, *_) in enumerate(self.words)
                       if prayer and k == PRAYER_AMIN and w == len(tab["formulas"][k]) - 1]
        # In congregation the imam's takbir is repeated by a second voice (the
        # muballigh): 32:16, Whisper heard «الله أكبر» twice. It may follow itself.
        again = np.array([k == REPEATED_FORMULA and w == 0 for k, w, *_ in self.words])
        self.bridge += [(i, again) for i, (k, w, *_) in enumerate(self.words)
                        if k == REPEATED_FORMULA and w == len(tab["formulas"][k]) - 1]
        self.emit_classes = V        # insertions are real phoneme emissions only


def _units(row: dict):
    """(phoneme, kind, is_run) units of one word."""
    merged = PN.merge(row["wasl"], row["start"], row["stop"])
    # An ayah's first word is phonetized as a start: its hamzat wasl (ٱ) is
    # voiced there but silent when the reciter joins it to the previous ayah.
    if row["text"].startswith("ٱ") and len(merged) > 1 and merged[0][0] == "ء":
        merged = [(merged[0][0], 1), (merged[1][0], 1)] + merged[2:]
    runs = set()
    for form in (row["wasl"], row["start"], row["stop"]):
        runs |= {m.group(0)[0] for m in re.finditer(r"(.)\1+", form)}
    return [(ch, kind, ch in runs) for ch, kind in merged]


def class_logprobs(lp: np.ndarray) -> np.ndarray:
    """Columns: 0 blank, 1..V-1 phonemes (vocab ids), V.. the same phoneme as a
    collapsed run that may contain blank frames."""
    run = np.logaddexp(lp, lp[:, :1] + RUN_BLANK)
    return np.concatenate([lp, run], axis=1)


def greedy(lp: np.ndarray) -> list[tuple[int, int]]:
    ids = lp.argmax(1)
    out, prev = [], 0
    for t, i in enumerate(ids):
        if i != prev and i != 0:
            out.append((t, int(i)))
        prev = i
    return out


@lru_cache(None)
def _inverse() -> dict[int, str]:
    return {i: p for p, i in PN.vocab().items()}


REGION_MARGIN = 4.0   # a different region scoring within this of the best is an acoustic tie.
# Calibrated: correct labelled clips are never closer than 8.0, real clips 64.6.


def search(lp: np.ndarray, frame: float, params: dict | None = None, prayer: bool = False) -> dict | None:
    cache = _searches.get()
    if cache is None:
        return _search(lp, frame, params, prayer)
    # The same greedy transcript can have very different Viterbi paths.
    # Cache the raw search only, before local evidence and envelope refinement
    # mutate it. Bound retained emissions, and keep retry mutations private.
    paths = cache[1]
    key = (lp.shape, lp.dtype, lp.tobytes(), frame, tuple(sorted((params or {}).items())), prayer)
    if key not in paths:
        result = _search(lp, frame, params, prayer)
        if len(paths) >= 4:
            return result
        paths[key] = result
    return deepcopy(paths[key])


def _plain(w: dict) -> str:
    return w["key"] if A.is_formula(w["key"]) else A.norm(PN.table()["ayahs"][w["key"]][w["modelWord"]]["text"])


def _landed_inside(occs: list[dict]) -> tuple[str, ...]:
    """Ayahs the path went back to without saying their first word. The decoder may return only
    to the start of the ayah before; «وَمَآ أَدْرَىٰكَ مَا لَيْلَةُ ٱلْقَدْرِ» (97:2) heard with a short
    «i» was taken for a return to «...فِى لَيْلَةِ ٱلْقَدْرِ» of 97:1, all of it skipped but those words."""
    place = lambda w: tuple(map(int, w["key"].split(":")))
    return tuple(sorted({y["key"] for x, y in zip(occs, occs[1:])
                         if not A.is_formula(x["key"]) and not A.is_formula(y["key"])
                         and y["modelWord"] and place(y) < place(x)}))


def _search(lp, frame, params, prayer):
    inv = _inverse()
    heard = skeleton_of("".join(inv[i] for _, i in greedy(lp)))
    regions = find_regions(heard)
    fuzzy = fuzzy_region(heard)
    if fuzzy and not any(set(fuzzy) & set(r) for r in regions):
        regions.append(fuzzy)
    if params and params.get("entry_ayah"):
        key = params["entry_ayah"]
        regions = [r[r.index(key):] if key in r else r for r in regions]
    if not regions:
        return None
    cl = class_logprobs(lp)
    lattices = [(region, PhoneLattice(region, params, prayer=prayer and (_leads(prayer, region) if isinstance(prayer, str) else _prayer(region)))) for region in regions]
    cells = max(len(cl) * (lat.C + 1) for _, lat in lattices)
    if cells > MAX_LATTICE_CELLS:
        # Viterbi traceback memory is ~21 bytes per frame x unit boundary; refuse
        # instead of risking the worker (skipping a region could change the winner).
        return {"tooLarge": cells}
    scored = []
    for region, lat in lattices:
        states, total = A.viterbi(cl, lat)
        scored.append((total, region, lat, states))
    scored.sort(key=lambda x: -x[0])
    total, region, lat, states = scored[0]
    occs = occurrences(states, lat, cl, frame)
    lost = _landed_inside(occs)
    if lost:
        other = PhoneLattice(region, {**(params or {}), "NO_RETURN": lost}, prayer=lat.prayer)
        path, score = A.viterbi(cl, other)
        straight = occurrences(path, other, cl, frame)
        said = lambda ws: [_plain(w) for w in ws]
        if said(straight) == said(occs) and not _landed_inside(straight):
            lat, states, total, occs = other, path, score, straight
    return {"total": total, "region": region, "occs": occs, "heard": heard, "states": states, "lattice": lat,
            "alternatives": [{"region": [r[0], r[-1]], "score": round(s, 2)} for s, r, *_ in scored[1:]],
            "ties": [f"{r[0]}..{r[-1]}" for s, r, *_ in scored[1:] if total - s < REGION_MARGIN]}


MIN_PACE = 0.5      # frames per required phoneme; correct outputs: min 0.25 on 1 of 221 clips, else >= 0.5
MAX_LATTICE_CELLS = 75_000_000   # about 1.5 GiB of traceback
# Local evidence (nats, forced CTC over the previous word, the word, the next word):
# a displayed word must explain its audio clearly better than leaving it out, unless
# its consonants were heard; a second copy of the word must not explain it better.
# Calibrated on 6,011 interior words of 221 clips and 82 whole-word deletions.
MIN_DELETION_MARGIN = 20.0   # with WEAK_COVERAGE: words the witnesses (engine) must confirm
WEAK_COVERAGE = 0.51         # coverage <= 0.5
MAX_REPEAT_MARGIN = 8.0
# absenceMargin (absence_margin per interior word): the audio is explained better
# with the word left out. 17,394 said words of 406 passing clips (15 Dec): at most 6.85
# once clip-edge neighbours are excluded; skipped words of the cut/omit leaks: up to 141.
ABSENCE_MIN = 10.0
HEARD = 0.2          # a unit is heard when its own phoneme reaches this posterior on its frames
MAX_TRANSITION_MISSING = 1   # edge consonants a word beside a formula may lack (one-letter slip)


def occurrences(states: list, lat: PhoneLattice, cl: np.ndarray, frame: float) -> list[dict]:
    """Word occurrences of a Viterbi path. Confidence and coverage use each
    unit's own phoneme posterior, never the blank mass a run unit may absorb."""
    V = lat.emit_classes
    out, cur = [], None
    for t, st in enumerate(states):
        if not st or st[0] != "arc":
            continue
        u = st[1]
        w = int(lat.word[u])
        if cur is None or w != cur["w"] or u < cur["pos"]:
            cur = {"w": w, "first": u, "pos": u, "start": t, "end": t + 1, "peak": {}}
            out.append(cur)
        cur["pos"], cur["end"] = u, t + 1
        ph = int(lat.cls[u]) % V
        cur["peak"][u] = max(cur["peak"].get(u, 0.0), float(np.exp(cl[t, ph])))
    result = []
    for n, o in enumerate(out):
        key, w, a, b = lat.words[o["w"]]
        # A clip edge that cuts this word: required consonants before the first
        # or after the last unit the path used (only the first and last word).
        cons = [u for u in range(a, b) if lat.required[u] and lat.consonant[u]]
        cut = "head" if n == 0 and any(u < o["first"] for u in cons) else \
              "tail" if n == len(out) - 1 and any(u > o["pos"] for u in cons) else None
        # Consonants: the model marks them reliably; short vowels often sit under blank.
        required = [u for u in range(a, b) if lat.required[u] and lat.consonant[u]] \
            or [u for u in range(a, b) if lat.required[u]]
        heard = [u for u in required if o["peak"].get(u, 0) >= HEARD]
        peaks = list(o["peak"].values())
        result.append({"key": key, "modelWord": w, "start": round(o["start"] * frame, 3),
                       "end": round(o["end"] * frame, 3), "emitEnd": round(o["end"] * frame, 3),
                       "confidence": round(float(np.mean(peaks)), 3),
                       "coverage": round(len(heard) / max(1, len(required)), 3),
                       # share of the word's required consonants the path emitted at all
                       "support": round(sum(u in o["peak"] for u in cons) / len(cons), 3) if cons else 1.0,
                       # False: the path emitted none of the word's required phonemes (consonant or vowel)
                       "heardRequired": any(u in o["peak"] for u in range(a, b) if lat.required[u])
                       or not any(lat.required[u] for u in range(a, b)),
                       # 40 ms frames per required phoneme: a word squeezed far below one
                       # frame per phoneme was not spoken there (a cut or skipped word
                       # the path stretched neighbouring sound over)
                       "pace": round((o["end"] - o["start"]) / max(1, sum(bool(lat.required[u]) for u in range(a, b))), 3),
                       # the path left before the word's last required consonant (a skipped ending)
                       **({"tailSkipped": True, "tailMissing": sum(u > o["pos"] for u in cons)}
                          if any(u > o["pos"] for u in cons) else {}),
                       # required consonants before the unit the path entered the word at
                       **({"headMissing": sum(u < o["first"] for u in cons)}
                          if any(u < o["first"] for u in cons) else {}),
                       **({"cut": cut} if cut else {})})
    return result


INFEASIBLE = -1e29   # _forced_score of units that cannot fit the frames


def _forced_score(cl: np.ndarray, units: list[int]) -> float:
    """Best CTC path score of `units` (each at least one frame, optional blanks
    between, required between equal neighbours) over all frames of `cl`."""
    n = len(units)
    if n == 0:
        return float(cl[:, 0].sum())
    S = 2 * n + 1
    em = np.empty((len(cl), S))
    em[:, 0::2] = cl[:, [0]]
    em[:, 1::2] = cl[:, units]
    hop = np.zeros(S, bool)
    hop[3::2] = np.array(units[1:]) != np.array(units[:-1])
    dp = np.full(S, -1e30)
    dp[0], dp[1] = em[0, 0], em[0, 1]
    # Both predecessor shifts share the same two unreachable leading states.
    padded = np.full(S + 2, -1e30)
    for t in range(1, len(cl)):
        padded[2:] = dp
        best = np.maximum(dp, padded[1:-1])
        np.maximum(best, padded[:-2], out=best, where=hop)
        dp = best + em[t]
    return float(max(dp[-1], dp[-2]))


def absence_margin(lp: np.ndarray, frame: float, before: dict, missing: list[tuple[str, int]],
                   after: dict, pad: int = 2) -> float:
    """How much better the audio from `before` to `after` (decoded words) is explained
    WITHOUT the canonical words `missing` ((key, modelWord)) between them: forced CTC
    over the required phonemes, without minus with. A large margin is positive evidence
    that the reciter left the words out; a small one means the decoder may have missed
    them (the counterfactual of deletionMargin, same scale)."""
    keys = list(dict.fromkeys([before["key"], *(k for k, _ in missing), after["key"]]))
    lat = PhoneLattice(keys, formulas=False)
    span = {(k, w): (a, b) for k, w, a, b in lat.words}
    units = lambda k, w: [int(lat.cls[u]) for u in range(*span[(k, w)]) if lat.required[u]]
    cl = class_logprobs(lp)
    win = cl[max(0, int(before["start"] / frame) - pad):min(len(cl), int(np.ceil(after["end"] / frame)) + pad)]
    edge = units(before["key"], before["modelWord"]), units(after["key"], after["modelWord"])
    mid = [c for k, w in missing for c in units(k, w)]
    without, with_ = _forced_score(win, edge[0] + edge[1]), _forced_score(win, edge[0] + mid + edge[1])
    if without <= INFEASIBLE or with_ <= INFEASIBLE:
        return float("nan")   # no room for a path: no evidence either way (never permission to excise)
    return without - with_


def local_evidence(cl: np.ndarray, states: list, lat: PhoneLattice, occs: list[dict], pad: int = 2) -> None:
    """Add deletionMargin and repeatMargin to every occurrence, formula and clip
    edge words included (in place; `occs` is occurrences() of the same path,
    same segmentation)."""
    segs, cur = [], None
    for t, st in enumerate(states):
        if not st or st[0] != "arc":
            continue
        u = st[1]
        w = int(lat.word[u])
        if cur is None or w != cur["w"] or u < cur["pos"]:
            cur = {"w": w, "pos": u, "units": [], "a": t, "b": t + 1}
            segs.append(cur)
        if not cur["units"] or cur["units"][-1] != u:
            cur["units"].append(u)
        cur["pos"], cur["b"] = u, t + 1
    if len(segs) != len(occs):
        raise RuntimeError("local_evidence: segmentation differs from occurrences()")
    cls = lambda us: [int(lat.cls[u]) for u in us]
    none = {"units": [], "a": None, "b": None}
    for i in range(len(segs)):
        # clip-edge words (and formula words) are tested too, with the one neighbour they have
        p = segs[i - 1] if i > 0 else none
        o = segs[i]
        n = segs[i + 1] if i + 1 < len(segs) else none
        a = p["a"] if p["a"] is not None else o["a"]
        b = n["b"] if n["b"] is not None else o["b"]
        win = cl[max(0, a - pad):min(len(cl), b + pad)]
        with_ = _forced_score(win, cls(p["units"] + o["units"] + n["units"]))
        occs[i]["deletionMargin"] = round(with_ - _forced_score(win, cls(p["units"] + n["units"])), 2)
        occs[i]["repeatMargin"] = round(_forced_score(win, cls(p["units"] + o["units"] * 2 + n["units"])) - with_, 2)
        if 1 <= i - 1 and i + 1 <= len(segs) - 2:
            # both neighbours interior too: a clip-edge neighbour may be cut short, and
            # forcing its whole canonical text pushes its sounds onto this word
            # (24:35 «نُورٍ» after a clip opening mid-«عَلَىٰ», 4 reciters, up to +12)
            # absence margin: the canonical words' required phonemes, without minus with
            # (absence_margin on the decoded neighbours): positive when the audio is
            # explained better with the word left out, whatever its own frames borrowed.
            need = lambda s: [int(lat.cls[u]) for u in range(lat.words[s["w"]][2], lat.words[s["w"]][3])
                              if lat.required[u]]
            without, with_all = _forced_score(win, need(p) + need(n)), _forced_score(win, need(p) + need(o) + need(n))
            # infeasible (the words cannot fit the frames): a word with no room is not
            # shown as said (99); no room even without it is no evidence (NaN)
            occs[i]["absenceMargin"] = (float("nan") if without <= INFEASIBLE else 99.0 if with_all <= INFEASIBLE
                                        else round(without - with_all, 2))


OWN_PAD = 0.08   # s; every real word the witness confirmed (58 of 58) is heard within its own span +-80 ms


def second_margins(lp2: np.ndarray, path, unproven: list[dict]) -> list[float]:
    """Deletion margin of each unproven word under a second phoneme model on the
    same 43 symbols, scored on this decoder's own segmentation (the path is the
    first model's; only the emissions change). A word whose own span (+-OWN_PAD)
    holds none of its required consonants under the second model gets -99: the
    margin's three-word window must not confirm it with a neighbour's frames."""
    import copy
    states, lat, occs, frame = path
    T = len(states)
    if not len(lp2) or abs(len(lp2) - T) > 2:
        raise RuntimeError(f"second_margins: {len(lp2)} frames against the path's {T} (grids differ)")
    if len(lp2) < T:
        lp2 = np.vstack([lp2, np.tile(lp2[-1:], (T - len(lp2), 1))])
    occs = copy.deepcopy(occs)
    local_evidence(class_logprobs(lp2[:T]), states, lat, occs)
    out = []
    for w in unproven:
        o = occs[w["pathIndex"]]
        if (o["key"], o["modelWord"]) != (w["key"], w["modelWord"]):
            raise RuntimeError(f"second_margins: path index {w['pathIndex']} is not {w['key']}:{w['modelWord']}")
        m = o.get("deletionMargin")
        key, mw, a, b = next(x for x in lat.words if (x[0], x[1]) == (o["key"], o["modelWord"]))
        units = [u for u in range(a, b) if lat.required[u] and lat.consonant[u]] or \
            [u for u in range(a, b) if lat.required[u]]
        t0 = max(0, int(round((o["start"] - OWN_PAD) / frame)))
        t1 = min(T, int(round((o["end"] + OWN_PAD) / frame)) + 1)
        own = t1 > t0 and any(np.exp(lp2[t0:t1, int(lat.cls[u]) % lat.emit_classes]).max() >= HEARD for u in units)
        out.append(float(m) if own and m is not None and np.isfinite(m) else -99.0)   # never fail open
    return out


def to_corpus_words(occs: list[dict]) -> list[dict]:
    corpus = A.assets()[2]
    out = []
    for o in occs:
        base = {"confidence": o["confidence"], "coverage": o["coverage"], "support": o["support"],
                "heardRequired": o["heardRequired"],
                "modelWord": o["modelWord"],
                **({"cut": o["cut"]} if "cut" in o else {}),
                **({"absenceMargin": o["absenceMargin"]} if "absenceMargin" in o else {})}
        if A.is_formula(o["key"]):
            out.append({"key": o["key"], "word": o["modelWord"], "start": o["start"], "end": o["end"], **base})
            continue
        targets = PN.corpus_map(o["key"])[o["modelWord"]]
        sizes = [max(1, len(A.norm(corpus[o["key"]]["words"][j]["arabic"]))) for j in targets]
        span, cursor = o["end"] - o["start"], o["start"]
        for j, size in zip(targets, sizes):
            end = round(cursor + span * size / sum(sizes), 3)
            prev = out[-1] if out else None
            if prev and prev["key"] == o["key"] and prev["word"] == j and prev["modelWord"] != o["modelWord"] \
                    and cursor - prev["end"] < 0.5:
                # Two phonetizer words spelling one display word: the weaker half decides.
                prev["end"] = end
                prev["confidence"] = min(prev["confidence"], o["confidence"])
                prev["coverage"] = min(prev["coverage"], o["coverage"])
                prev["support"] = min(prev["support"], o["support"])
                prev["heardRequired"] = prev["heardRequired"] and o["heardRequired"]
                prev["parts"].append(o["modelWord"])
                if "cut" in o:
                    prev["cut"] = o["cut"]
            else:
                out.append({"key": o["key"], "word": j, "start": round(cursor, 3), "end": end, **base,
                            "parts": [o["modelWord"]]})
            cursor = end
    # A display word spelled by several phonetizer words (37:130 إِلْ يَاسِينَ) is
    # whole only if every one of them was spoken.
    for n, w in enumerate(out):
        parts = w.pop("parts", None)
        if parts is None:
            continue
        need = [m for m, ts in enumerate(PN.corpus_map(w["key"])) if w["word"] in ts]
        missing = [m for m in need if m not in parts]
        if not missing:
            continue
        if n == len(out) - 1 and min(missing) > max(parts):
            w["cut"] = "tail"
        elif n == 0 and max(missing) < min(parts):
            w["cut"] = "head"
        else:
            w["heardRequired"] = False
    return out


# An edge word this far below the clip's voice cannot be heard (28:18 after a fade: 47 dB).
# The softest of 1,412 shown edge words of real clips and cuts lies 27 dB below.
INAUDIBLE_DB = 35.0


def inaudible(o: dict, env: np.ndarray | None) -> bool:
    if env is None or not len(env):
        return False
    seg = env[int(o["start"] / A.ENV_HOP):max(int(o["start"] / A.ENV_HOP) + 1, int(o["end"] / A.ENV_HOP))]
    return len(seg) > 0 and float(np.percentile(seg, 90)) < float(np.percentile(env, 90)) - INAUDIBLE_DB


def align_logprobs(lp: np.ndarray, frame: float, env: np.ndarray | None = None, params: dict | None = None,
                   prayer: bool = False) -> dict:
    """`lp`: muaalem phoneme log-probabilities (T x V, blank = column 0). `params`
    overrides decoder PARAMS for this call only; `prayer` chains al-Fatiha's last ayah
    and Āmīn in front of passages outside it (engine: tried only for an unexplained start)."""
    found = search(lp, frame, params, prayer)
    if not found:
        return {"status": "no_passage", "words": []}
    if "tooLarge" in found:
        return {"status": "too_large_to_align", "words": []}
    occs = found["occs"]
    local_evidence(class_logprobs(lp), found["states"], found["lattice"], occs)
    path_occs = list(occs)      # the whole decoded path, before fragments are hidden
    # An opening formula the clip cut is not shown: a fragment of it (ٱلرَّجِيمِ alone)
    # is not a card. It must start at its first word and that word must be whole.
    while occs and A.is_formula(occs[0]["key"]) and (occs[0]["modelWord"] != 0 or occs[0].get("cut") == "head"):
        cut = occs.pop(0)      # only this copy: a whole one after it is checked like any other
        while occs and (occs[0]["key"], occs[0]["modelWord"]) == (cut["key"], cut["modelWord"] + 1):
            cut = occs.pop(0)
    # Likewise a closing formula the clip cuts (it ends inside it, or cuts its last
    # word: «ءَا» of آمين) is not shown; its audio stays on the path.
    while occs and A.is_formula(occs[-1]["key"]):
        k, key = len(occs) - 1, occs[-1]["key"]
        while k > 0 and occs[k - 1]["key"] == key and occs[k - 1]["modelWord"] == occs[k]["modelWord"] - 1:
            k -= 1
        n = len(PN.table()["formulas"][key])
        if occs[-1]["modelWord"] == n - 1 and occs[-1].get("cut") != "tail":
            break
        del occs[k:]
    # Every formula shown must be spoken whole and in order (the card builder
    # would otherwise silently join the words around a missing one).
    incomplete, i = [], 0
    while i < len(occs):
        if not A.is_formula(occs[i]["key"]):
            i += 1
            continue
        j = i
        while j + 1 < len(occs) and occs[j + 1]["key"] == occs[i]["key"] and \
                occs[j + 1]["modelWord"] == occs[j]["modelWord"] + 1:
            j += 1
        key = occs[i]["key"]
        n = len(PN.table()["formulas"][key])
        if [o["modelWord"] for o in occs[i:j + 1]] != list(range(n)) or any("cut" in o for o in occs[i:j + 1]) \
                or occs[i].get("headMissing") or occs[j].get("tailSkipped"):
            incomplete.append(key)
        # Formula edges and the prayer bridge are free transitions: the path may leave
        # or enter a word there past consonants it never emitted. One such consonant is
        # the owner's one-letter slip; more is not the word.
        prev_, next_ = (occs[i - 1] if i > 0 else None), (occs[j + 1] if j + 1 < len(occs) else None)
        torn = [f"{o['key']}:{o['modelWord']}" for o, side in ((prev_, "tailMissing"), (next_, "headMissing"))
                if o is not None and not A.is_formula(o["key"]) and "cut" not in o
                and o.get(side, 0) > MAX_TRANSITION_MISSING]
        if torn:
            incomplete.append(f"{key} (next to a word missing its edge consonants: {', '.join(torn)})")
        # Placement is checked on the path itself: the decoder's unit closure may
        # skip ayah units into a formula, around the transitions that enforce it.
        prev = occs[i - 1] if i > 0 else None
        nxt = occs[j + 1] if j + 1 < len(occs) else None
        ayah_end = lambda o: o is not None and not A.is_formula(o["key"]) and \
            o["modelWord"] == len(PN.table()["ayahs"][o["key"]]) - 1 and "cut" not in o and not o.get("tailSkipped")
        # Āmīn may also open a clip cut just after al-Fatiha, right before an ayah's first word.
        opens = prev is None and nxt is not None and not A.is_formula(nxt["key"]) and nxt["modelWord"] == 0 \
            and "cut" not in nxt
        if key in A.FORMULA_AFTER_AYAH and not (ayah_end(prev) and prev["key"] == A.FORMULA_AFTER_AYAH[key]) \
                and not (key == PRAYER_AMIN and opens):
            incomplete.append(f"{key} (not right after {A.FORMULA_AFTER_AYAH[key]})")
        elif key in A.FORMULA_AYAH_EDGE and key in A.FORMULAS_AFTER and not ayah_end(prev):
            incomplete.append(f"{key} (not after a whole ayah)")
        elif key in A.FORMULA_AYAH_EDGE and key in A.FORMULAS_BEFORE and nxt is not None and not (
                not A.is_formula(nxt["key"]) and nxt["modelWord"] == 0) and not (
                key == REPEATED_FORMULA and nxt["key"] == key and nxt["modelWord"] == 0):
            incomplete.append(f"{key} (not before an ayah's first word)")
        i = j + 1
    # Edge fragments are not shown: a clip-edge word none of whose consonants
    # was emitted, or one squeezed below MIN_PACE (w008: a 40 ms click left from
    # the cut word "heard" as a whole word). At most two per edge.
    # No word is spoken in two 40 ms frames; the shortest edge word any label keeps is 0.18 s.
    fragment = lambda o: not A.is_formula(o["key"]) and (
        o["support"] == 0 or o["pace"] < MIN_PACE or o["end"] - o["start"] < 2.5 * frame or inaudible(o, env))
    dropped = []
    for _ in range(2):
        if len(occs) > 1 and fragment(occs[0]):
            dropped.append(occs.pop(0))
        if len(occs) > 1 and fragment(occs[-1]):
            dropped.append(occs.pop())
    # Measured over the whole decoded path (calibrated that way): speech a hidden
    # fragment was stretched over still counts as unexplained.
    # Interior words only: a clip edge may cut a word short by design.
    ayah_occs = [o for o in occs if not A.is_formula(o["key"])]
    compressed = [f"{o['key']}:{o['modelWord']}" for o in ayah_occs[1:-1] if o["pace"] < MIN_PACE]
    # Formula and clip-edge words are tested too; a word the clip boundary cuts is
    # shown by policy (an absent one is removed by the fragment rule above).
    at = {id(o): i for i, o in enumerate(path_occs)}
    # A word is unproven when the path barely needs it and most of its required
    # consonants were not emitted in its span (deleting it costs under
    # MIN_DELETION_MARGIN with coverage < WEAK_COVERAGE; NaN counts as unproven), or
    # when it is interior and none of its required consonants was emitted at all: a
    # borrowed vowel is no evidence (30:52 «وَلَا» fitted into «ٱلْمَوْتَىٰ»'s elongation).
    # Not widened to every low-margin word: short words merged into the next one
    # («أَن لَّا», «مِّن», «إِلَى ٱللَّهِ») are heard (coverage 1) yet barely needed, and
    # the witnesses miss them: 12 correct clips (verified reviewed-06 among them) held,
    # 14 December 2026 study of 653 real and 93 deleted words.
    interior = {id(o) for o in ayah_occs[1:-1]}
    unproven = [{"key": o["key"], "modelWord": o["modelWord"], "start": o["start"], "end": o["end"],
                 "pathIndex": at[id(o)]}
                for o in occs
                if "cut" not in o and (not o.get("deletionMargin", 99) >= MIN_DELETION_MARGIN
                                       and o["coverage"] < WEAK_COVERAGE
                                       or id(o) in interior and o["support"] == 0)]
    hidden_repeats = [f"{o['key']}:{o['modelWord']}" for o in ayah_occs if o.get("repeatMargin", -99) > MAX_REPEAT_MARGIN]
    absent = [f"{o['key']}:{o['modelWord']}" for o in occs if o.get("absenceMargin", -99) >= ABSENCE_MIN]
    unexplained = unexplained_speech(lp, frame, found["states"], found["lattice"], path_occs)
    slips = recitation_slips(np.exp(lp), frame, found["states"], found["lattice"])
    substituted = restart_substitutions(class_logprobs(lp), found["lattice"], occs, frame)
    A.refine_onsets(occs, env)
    return {"status": "aligned", "region": found["region"], "score": round(found["total"], 2),
            "alternatives": found["alternatives"], "recoveredRuns": [], "words": to_corpus_words(occs),
            "ambiguousWith": found["ties"] + duplicate_span(occs), "unexplainedSpeech": unexplained,
            "incompleteFormulas": incomplete, "compressedWords": compressed,
            "unprovenWords": unproven, "hiddenRepeats": hidden_repeats, "absentWords": absent, "restartSubstitutions": substituted, "recitationSlips": slips,
            # the same findings with each occurrence's own time span (several copies of a word share its ID)
            "hiddenRepeatSpans": [[o["start"], o["end"]] for o in ayah_occs
                                  if o.get("repeatMargin", -99) > MAX_REPEAT_MARGIN],
            "_path": (found["states"], found["lattice"], path_occs, frame),   # for second-model margins; not serialized
            "cutWordsNotShown": [{"key": o["key"], "modelWord": o["modelWord"], "start": o["start"], "end": o["end"], "support": o["support"], "pace": o["pace"]}
                                 for o in dropped]}


UNEXPLAINED_MASS = 11.0   # per UNEXPLAINED_WINDOW seconds: frames of phoneme probability that is
UNEXPLAINED_WINDOW = 2.0  # neither blank nor the phoneme the path claims at that frame.
# Calibrated on 132 labelled clips: correct clips reach 9.9 at most; a mumbled
# repeat copy that the path absorbed (reviewed-10) reaches 12.3. Silence adds nothing.


SLIP_CANON_MAX = 0.1    # the canonical consonant is barely heard at its own frames...
SLIP_OTHER_MIN = 0.8    # ...while one different consonant is heard confidently
SLIP_MAX_GAP = 8        # frames: a skipped consonant is judged on the gap it leaves


def word_skeleton(key: str, model_word: int) -> tuple[str, ...]:
    """Consonants of a word's connected phoneme form, in order (geminates once):
    the same units, in the same order, as the lattice's required consonants."""
    rows = PN.table()["ayahs"][key]
    if not 0 <= model_word < len(rows):
        return ()
    return tuple(ch for ch in PN._collapse(rows[model_word]["wasl"]) if ch in CONSONANTS)


def word_form(key: str, model_word: int) -> tuple[str, ...]:
    """A word's connected phoneme form, vowels included (geminates once)."""
    rows = PN.table()["ayahs"][key]
    return tuple(PN._collapse(rows[model_word]["wasl"])) if 0 <= model_word < len(rows) else ()


@lru_cache(None)
def _variant_index() -> tuple[dict, dict]:
    """Full phoneme forms of words by (previous word's skeleton, word skeleton) and
    by (word skeleton, next word's skeleton), for adjacent words across the Quran,
    joined across ayahs but never across surahs."""
    tab = PN.table()["ayahs"]
    by_surah: dict[str, list] = {}
    for key in sorted(tab, key=lambda k: tuple(map(int, k.split(":")))):
        by_surah.setdefault(key.split(":")[0], []).extend(
            (word_skeleton(key, w), word_form(key, w)) for w in range(len(tab[key])))
    left: dict = {}
    right: dict = {}
    for seq in by_surah.values():
        for (s1, f1), (s2, f2) in zip(seq, seq[1:]):
            if s1 and s2:
                left.setdefault((s1, s2), set()).add(f2)
                right.setdefault((s1, s2), set()).add(f1)
    return left, right


def _same_outside(form: tuple, other: tuple, i: int) -> bool:
    """Equal before consonant i and from the next consonant on: a slip changes the
    consonant and possibly the vowel after it (عليهم -> عليكم), not the rest of
    the word (34:13 ءَالَ with ع is not 38:22 عَلَىٰ: their vowels differ elsewhere)."""
    def split(f, k):
        nxt = next((j for j in range(k + 1, len(f)) if f[j] in CONSONANTS), len(f))
        return f[:k], f[nxt:]
    cons = [j for j, ch in enumerate(other) if ch in CONSONANTS]
    p = sum(1 for ch in form[:i] if ch in CONSONANTS)
    return p < len(cons) and split(form, i) == split(other, cons[p])


def mutashabih(form: tuple, position: int, heard: str, prev: tuple = (), nxt: tuple = ()) -> tuple | None:
    """A word of another verse that this word becomes when its consonant number
    `position` is heard as `heard`, standing next to the same neighbour (`prev`/
    `nxt` skeletons) there: a slip into a similar verse (22:56 فالذين heard as
    والذين, as in والذين امنوا). Phoneme space, so spelling never decides it."""
    cons = [i for i, ch in enumerate(form) if ch in CONSONANTS]
    if not 0 <= position < len(cons) or form[cons[position]] == heard:
        return None
    i = cons[position]
    skel = tuple(form[j] for j in cons)
    variant = skel[:position] + (heard,) + skel[position + 1:]
    left, right = _variant_index()
    candidates = (left.get((prev, variant), set()) if prev else set()) | \
                 (right.get((variant, nxt), set()) if nxt else set())
    for other in sorted(candidates):
        if other != form and _same_outside(form, other, i):
            return other
    return None


def recitation_slips(probs: np.ndarray, frame: float, states: list, lat: PhoneLattice) -> list[dict]:
    """Consonants of the forced path the model confidently heard as a different
    consonant, kept only when the heard variant is a phrase of another verse.
    A lone confident substitution is common (assimilation, music); a substitution
    that lands on another verse's wording is the classic recitation slip.
    A consonant is judged on its own arc frames (base and continuation together)
    or, when the path skipped it, on the short gap between its neighbours' frames.
    Measured 2026-12-12: 49 lone substitutions in 30 of 88 real clips, of which
    only the 22:56 slip (2 uploads, confirmed by two other listeners) is a phrase
    of another verse.
    Each spoken copy of a repeated word is judged on its own frames: a clean
    first copy must not hide a slip in the second."""
    inv, V = _inverse(), lat.emit_classes
    consonants = np.array([i for i in range(1, probs.shape[1]) if inv.get(i) in CONSONANTS])
    T = len(states)
    arcs = [(t, int(st[1])) for t, st in enumerate(states) if st and st[0] == "arc"]
    word_of = np.full(lat.C, -1, int)
    for wi, (_, _, a, b) in enumerate(lat.words):
        word_of[a:b] = wi
    visits: dict[int, list] = {}
    for i, (t, u) in enumerate(arcs):
        visits.setdefault(int(word_of[u]), []).append((i, t, u))
    out = []
    for wi, (key, mw, a, b) in enumerate(lat.words):
        if A.is_formula(key):
            continue
        skel = word_skeleton(key, mw)
        bases = [u for u in range(a, b) if int(lat.cls[u]) < V and lat.unit_kind[u] != 1
                 and inv.get(int(lat.cls[u])) in CONSONANTS]
        if len(bases) != len(skel):
            continue                     # unit table and skeleton disagree: never guess
        neighbour = lambda j: (word_skeleton(*lat.words[j][:2])
                               if 0 <= j < len(lat.words) and not A.is_formula(lat.words[j][0])
                               and lat.words[j][0].split(":")[0] == key.split(":")[0] else ())
        prev, nxt = neighbour(wi - 1), neighbour(wi + 1)
        # the word's spoken copies: runs of path frames inside its units, split
        # where the path leaves the word or steps back to an earlier unit
        copies, run = [], None
        if wi not in visits:             # wholly skipped: judged on the gap it leaves
            before = max((t for t, u in arcs if u < a), default=-1)
            after = min((t for t, u in arcs if u >= b), default=T)
            copies.append({"i0": None, "i1": None, "visits": [], "before": before, "after": after})
        for i, t, u in visits.get(wi, []):
            if run is None or i != run["i1"] + 1 or u < run["visits"][-1][1]:
                run = {"i0": i, "visits": []}
                copies.append(run)
            run["visits"].append((t, u))
            run["i1"] = i
        for n_copy, copy in enumerate(copies):
            first, last = {}, {}
            for t, u in copy["visits"]:
                first.setdefault(u, t)
                last[u] = t
            if copy["i0"] is None:
                before, after = copy["before"], copy["after"]
            else:
                before = arcs[copy["i0"] - 1][0] if copy["i0"] > 0 else -1
                after = arcs[copy["i1"] + 1][0] if copy["i1"] + 1 < len(arcs) else T
            # A consonant can be judged in a gap. Locate its copy by the
            # actual visits, independently of that consonant's timestamp.
            span = ((copy["visits"][0][0] * frame, (copy["visits"][-1][0] + 1) * frame)
                    if copy["visits"] else None)
            for p, u in enumerate(bases):
                units = [u] + ([u + 1] if u + 1 < b and int(lat.cls[u + 1]) == int(lat.cls[u]) + V else [])
                frames = [t for v in units if v in last for t in range(first[v], last[v] + 1)]
                if not frames:
                    # judged on the gap between its neighbours in this copy
                    lo = max([last[v] for v in last if v < units[0]], default=before) + 1
                    hi = min([first[v] for v in first if v > units[-1]], default=after)
                    if not 0 < hi - lo <= SLIP_MAX_GAP:
                        continue
                    frames = list(range(lo, hi))
                out += [{**x, "copy": f"{wi}.{n_copy}", "copySpan": span}
                        for x in _slip(probs, frames, frame, lat, inv, consonants, key, mw, p, u, prev, nxt)]
    return out


def _slip(probs, frames, frame, lat, inv, consonants, key, mw, p, u, prev, nxt) -> list[dict]:
    """The slip found at unit u over these frames, if any."""
    seg = probs[frames]
    c = int(lat.cls[u])
    others = consonants[consonants != c]
    j = int(others[np.argmax(seg[:, others].max(axis=0))])
    if seg[:, c].max() >= SLIP_CANON_MAX or seg[:, j].max() < SLIP_OTHER_MIN:
        return []
    variant = mutashabih(word_form(key, mw), p, inv[j], prev, nxt)
    if not variant:
        return []
    return [{"key": key, "modelWord": mw, "word": PN.table()["ayahs"][key][mw]["text"],
             "canonical": inv[c], "heard": inv[j], "variant": "".join(variant),
             "start": round(frames[0] * frame, 2)}]


# restart_substitutions (emission spans, 15 Dec 2026): across 890 restarted words of 227
# real passing clips no neighbouring canonical word fits a restarted word's own frames
# better by more than 4.2, and no shown word was infeasible; of 35 repeated-phrase cut
# clips only the 3:17 leak (a cut «ٱلصَّـٰبِرِينَ» shown as «وَٱلصَّـٰدِقِينَ») exceeds 0: 34.2.
# One known positive: a synthetic substitution 12 nats better still passes (Astra review 3).
RESTART_SUB_MIN = 15.0


def restart_margins(cl: np.ndarray, lat, occs: list[dict], frame: float) -> list[dict]:
    """At each restart (a backward jump of the path), the first two restarted words,
    each over its own emission span: forced score of the best canonical word within two
    places minus the shown word's (`margin`; inf when the shown word cannot fit its frames
    while a neighbour can). Computed before refine_onsets: display timing is no proof."""
    idx = {(k, w): i for i, (k, w, a, b) in enumerate(lat.words)}
    req = lambda i: [int(lat.cls[u]) for u in range(lat.words[i][2], lat.words[i][3]) if lat.required[u]]
    ay = [o for o in occs if not A.is_formula(o["key"])]
    out = []
    for p, o, o2 in zip(ay, ay[1:], ay[2:] + [None]):
        pi, oi = idx.get((p["key"], p["modelWord"])), idx.get((o["key"], o["modelWord"]))
        if pi is None or oi is None or oi > pi:
            continue
        for q in (o, o2):
            qi = idx.get((q["key"], q["modelWord"])) if q is not None else None
            if qi is None:
                continue
            a, b = int(round(q["start"] / frame)), int(round(q["end"] / frame))
            win = cl[a:max(a + 1, b)]
            own = _forced_score(win, req(qi))
            alts = [_forced_score(win, req(j)) for j in range(max(0, qi - 2), min(len(lat.words), qi + 3))
                    if j != qi and not A.is_formula(lat.words[j][0]) and lat.words[j][:2] != lat.words[qi][:2]]
            alts = [x for x in alts if x > INFEASIBLE]
            if not alts:
                continue        # no neighbour fits either: no evidence either way
            margin = float("inf") if own <= INFEASIBLE else max(alts) - own
            out.append({"key": q["key"], "modelWord": q["modelWord"], "start": q["start"], "margin": margin})
    return out


def restart_substitutions(cl: np.ndarray, lat, occs: list[dict], frame: float) -> list[str]:
    """Words shown at a restart whose own frames fit a canonical word within two places
    of them much better than the shown word (RESTART_SUB_MIN), or that cannot fit their
    frames at all while a neighbour can: the decoder re-entered the ayah at a word the
    reciter did not say there (a cut copy of a repeated phrase, or a slip into a
    near-identical neighbour)."""
    return sorted({f"{m['key']}:{m['modelWord']}" for m in restart_margins(cl, lat, occs, frame)
                   if m["margin"] >= RESTART_SUB_MIN})


def unexplained_speech(lp: np.ndarray, frame: float, states: list, lat, occs: list[dict]) -> list[str]:
    """Spans where the model hears speech that the forced path does not explain
    (blank, garbage or another phoneme)."""
    if not occs:
        return []
    P = np.exp(lp)
    V = lat.emit_classes
    own = np.array([P[t, int(lat.cls[st[1]]) % V] if st and st[0] == "arc" else 0.0
                    for t, st in enumerate(states)])
    # Whole clip, edges included: speech before the first or after the last word
    # (a second passage, an unsubtitled intro) is unexplained too (fail closed).
    # On 88 real clips this adds one hold (a spoken intro before 2:10).
    u = np.clip(1.0 - P[:, 0] - own, 0.0, None)
    w = max(1, int(UNEXPLAINED_WINDOW / frame))
    if len(u) < w:
        return []
    sums = np.convolve(u, np.ones(w), "valid")
    out, t = [], 0
    hot = np.flatnonzero(sums >= UNEXPLAINED_MASS)
    while t < len(hot):
        s0 = hot[t]
        while t + 1 < len(hot) and hot[t + 1] <= hot[t] + w:
            t += 1
        out.append(f"{s0 * frame:.2f}-{(hot[t] + w) * frame:.2f} s")
        t += 1
    return out


@lru_cache(None)
def _word_seq():
    """Every ayah word of the Quran in order, with its normalized written text and
    connected phonemes, and indexes from each to its positions."""
    seq, texts, phones = [], [], []
    for key, rows in PN.table()["ayahs"].items():
        for w, r in enumerate(rows):
            seq.append((key, w))
            texts.append(A.norm(r["text"]))
            phones.append(r["wasl"])
    by_text, by_phone = defaultdict(list), defaultdict(list)
    for i, (t, ph) in enumerate(zip(texts, phones)):
        by_text[t].append(i)
        by_phone[ph].append(i)
    return seq, texts, phones, by_text, by_phone, {kw: i for i, kw in enumerate(seq)}


def duplicate_span(occs: list[dict]) -> list[str]:
    """Other places in the Quran with the exact canonical words the clip covers
    (from its first to its last canonical word, repeats included): the same
    written words (55:13), or the same connected phonemes (17:48 / 25:9).
    Non-empty means the ayah IDs cannot be decided from the audio. Word-level,
    so it is symmetric (15:5 <-> 23:43) and independent of the region search."""
    seq, texts, phones, by_text, by_phone, at = _word_seq()
    pos = [at[(o["key"], o["modelWord"])] for o in occs if not A.is_formula(o["key"])]
    if not pos:
        return []
    i0, n = min(pos), max(pos) - min(pos) + 1
    mine_t, mine_p = texts[i0:i0 + n], phones[i0:i0 + n]
    others = set()
    for p in set(by_text[texts[i0]]) | set(by_phone[phones[i0]]):
        if p != i0 and (texts[p:p + n] == mine_t or phones[p:p + n] == mine_p):
            others.add(seq[p][0])
    order = {k: i for i, k in enumerate(PN.table()["ayahs"])}
    return sorted(others, key=order.get)


def logprobs(audio: np.ndarray) -> tuple[np.ndarray, float]:
    """Phoneme log-probabilities over the whole clip and the frame step (s)."""
    return PH.logprobs(audio)
