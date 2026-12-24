#!/usr/bin/env python3
"""Canonical Quran text in the phoneme alphabet of the acoustic model (muaalem).

For every display word of every ayah (Hafs) this table holds three spoken forms,
all produced by the pinned quran-transcript phonetizer (the same compiler that
made the model's training targets):

  wasl   the word inside its ayah as recited continuously (cross-word rules applied)
  start  the word when recitation begins at it (ibtida: hamzat wasl voiced, no
         assimilation from the previous word)
  stop   the word when recitation stops after it (waqf form)

The aligner merges them into one unit sequence (`units`): units every form
shares are required; units only some forms have are optional. Runs of one
phoneme (madd counts, gemination) collapse to one unit, so the elongation a
reciter chooses never has to match a fixed count.

Build once (about 10 minutes, CPU):  .venv/bin/python scripts/v2/phones.py --build
"""
from __future__ import annotations

import difflib
import hashlib
import json
import re
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools/quran-phonetics/deps"), str(ROOT / "scripts/v2")]
TABLE = ROOT / "models/quran-phones/hafs-phones-v1.json"
ATTRIBUTES = dict(rewaya="hafs", madd_monfasel_len=4, madd_mottasel_len=4,
                  madd_mottasel_waqf=4, madd_aared_len=4)
FORMULA_TEXT = {
    "formula:istiadhah": "أَعُوذُ بِٱللَّهِ مِنَ ٱلشَّيْطَـٰنِ ٱلرَّجِيمِ",
    "formula:bismillah": "بِسْمِ ٱللَّهِ ٱلرَّحْمَـٰنِ ٱلرَّحِيمِ",
    "formula:closing": "صَدَقَ ٱللَّهُ ٱلْعَظِيمُ",
    "formula:amin": "ءَامِينَ",          # said after 1:7 only (align.FORMULA_AFTER_AYAH)
    "formula:takbir": "ٱللَّهُ أَكْبَرُ",   # a prayer recording's takbir, before the passage...
    "formula:takbir_end": "ٱللَّهُ أَكْبَرُ",   # ...or after it
}


def _phonetize(words: list[str]) -> list[str]:
    """Phonemes owned by each word of a connected text (shared phonemes go to
    the earlier word). The last word is in its stop (waqf) form."""
    from quran_transcript import MoshafAttributes, quran_phonetizer
    text = " ".join(words)
    out = quran_phonetizer(text, MoshafAttributes(**ATTRIBUTES), remove_spaces=True)
    owners = [set() for _ in out.phonemes]
    pos = 0
    for i, w in enumerate(words):
        for mp in out.mappings[pos:pos + len(w)]:
            if not mp.deleted:
                for j in range(*mp.pos):
                    owners[j].add(i)
        pos += len(w) + 1
    result = [""] * len(words)
    for ch, ow in zip(out.phonemes, owners):
        if ow:
            result[min(ow)] += ch
    return result


def _words_of(key: str) -> list[str]:
    from quran_transcript import Aya
    s, a = map(int, key.split(":"))
    return Aya(s, a).get().uthmani.split()


def _forms(words: list[str]) -> list[dict]:
    wasl = _phonetize(words)
    rows = []
    for i, w in enumerate(words):
        start = _phonetize(words[i:i + 2])[0] if i + 1 < len(words) else _phonetize([w])[0]
        stop = _phonetize(words[max(0, i - 1):i + 1])[-1]
        rows.append({"text": w, "wasl": wasl[i], "start": start, "stop": stop})
    return rows


def build() -> None:
    import quran_transcript
    import align as A
    corpus = A.assets()[2]
    table = {"phonetizer": f"quran-transcript {quran_transcript.__version__}" if hasattr(quran_transcript, "__version__")
             else "quran-transcript 0.6.1", "attributes": ATTRIBUTES, "ayahs": {}, "formulas": {}}
    for n, key in enumerate(corpus):
        table["ayahs"][key] = _forms(_words_of(key))
        if n % 500 == 0:
            print(n, key, flush=True)
    for key, text in FORMULA_TEXT.items():
        table["formulas"][key] = _forms(text.split())
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(table, ensure_ascii=False, separators=(",", ":"))
    TABLE.write_text(data, encoding="utf-8")
    (TABLE.parent / "provenance.json").write_text(json.dumps({
        "file": TABLE.name, "sha256": hashlib.sha256(data.encode()).hexdigest(),
        "built_by": "scripts/v2/phones.py --build", "phonetizer": table["phonetizer"],
        "attributes": ATTRIBUTES, "text": "quran_transcript Aya(...).uthmani (Hafs)"}, indent=1), encoding="utf-8")
    print("wrote", TABLE, len(data) // 1024, "KiB")


@lru_cache(None)
def table() -> dict:
    return json.loads(TABLE.read_text(encoding="utf-8"))


@lru_cache(None)
def vocab() -> dict[str, int]:
    return json.loads((ROOT / "models/muaalem-v3_2/vocab.json").read_text(encoding="utf-8"))["phonemes"]


def _collapse(p: str) -> list[str]:
    return [m.group(0)[0] for m in re.finditer(r"(.)\1*", p)]


def merge(wasl: str, start: str, stop: str) -> list[tuple[str, int]]:
    """One unit sequence for the three forms: (phoneme, kind) where kind 0 is
    required, 1 optional (absent from the connected form: a start or stop
    variant), 2 optional when entering or leaving here (present in the
    connected form but dropped by the start or stop form)."""
    base = _collapse(wasl)
    kinds = [0] * len(base)
    extra_before = [[] for _ in range(len(base) + 1)]
    for variant in (_collapse(start), _collapse(stop)):
        sm = difflib.SequenceMatcher(None, base, variant, autojunk=False)
        for op, a0, a1, b0, b1 in sm.get_opcodes():
            if op in ("delete", "replace"):
                for i in range(a0, a1):
                    kinds[i] = 2
            if op in ("insert", "replace"):
                for ch in variant[b0:b1]:
                    if ch not in extra_before[a0]:
                        extra_before[a0].append(ch)
    out = []
    for i in range(len(base) + 1):
        out += [(ch, 1) for ch in extra_before[i]]
        if i < len(base):
            out.append((base[i], kinds[i]))
    return out


@lru_cache(None)
def corpus_map(key: str) -> tuple[tuple[int, ...], ...]:
    """Display-corpus words for each phonetizer word (4 ayahs split differently)."""
    import align as A
    qt = [A.norm(r["text"]) for r in table()["ayahs"][key]]
    cw = [A.norm(w["arabic"]).replace(" ", "") for w in A.assets()[2][key]["words"]]
    if len(qt) == len(cw):
        return tuple((i,) for i in range(len(qt)))
    q_owner = [i for i, w in enumerate(qt) for _ in w]
    c_owner = [i for i, w in enumerate(cw) for _ in w]
    sm = difflib.SequenceMatcher(None, "".join(qt), "".join(cw), autojunk=False)
    votes = [dict() for _ in qt]
    for a, b, n in sm.get_matching_blocks():
        for k in range(n):
            v = votes[q_owner[a + k]]
            v[c_owner[b + k]] = v.get(c_owner[b + k], 0) + 1
    out = []
    for v in votes:
        top = max(v.values())
        out.append(tuple(sorted(j for j, c in v.items() if c >= top / 3)))
    return tuple(out)


if __name__ == "__main__":
    if "--build" in sys.argv:
        build()
