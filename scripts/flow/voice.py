"""Name a reciter by voice, from recitations whose own post already named the reciter.

A fallback, and a veto: a voice is compared with the library's text-named recitations, and
gives a name only when it is close to one reciter's voice and clearly further from every
other's; otherwise it says nothing. It never replaces a caption's name with its own, but a
name it clearly contradicts is dropped ("this kid sounds exactly like Sheikh X").
Names given by voice are never used as references, so a mistake cannot spread.

Measured on 2026-12-21, each of 354 text-named recitations with its own post hidden: see
docs/flow.md. Google's Gemini recognised none of 13 famous reciters by voice.
"""
from __future__ import annotations

import json
import subprocess

import numpy as np

import db

WORKER = db.ROOT / "scripts" / "flow" / "voice_worker.py"
PY = db.ROOT / ".venv" / "bin" / "python"
MIN_SIM = 0.70        # mean similarity to the reciter's three closest posts
MIN_MARGIN = 0.15     # ... and this much above the next reciter
MIN_POSTS = 2         # a reciter known from one post is not a reference
OTHER_VOICE = 0.50    # a written name is not believed when even the closest of that reciter's other posts is
                      # below this (the closest, not the mean: one wrongly named post must not cost the right ones)
SOURCE = "voice match"


def fingerprint_missing(con) -> int:
    """Make the fingerprints new audio still lacks. Returns how many were made."""
    rows = con.execute("SELECT audio_id, path FROM audio WHERE voice IS NULL").fetchall()
    if not rows:
        return 0
    p = subprocess.run([str(PY), str(WORKER)], input=json.dumps([r["path"] for r in rows]), text=True,
                       capture_output=True, timeout=120 + 5 * len(rows), cwd=db.ROOT)
    ids = {r["path"]: r["audio_id"] for r in rows}
    done = [json.loads(line) for line in p.stdout.splitlines()]
    with db.tx(con):
        for d in done:
            con.execute("UPDATE audio SET voice=? WHERE audio_id=?", (json.dumps(d.get("voice", [])), ids[d["path"]]))
            if "error" in d:
                db.log(con, "voice", f"{ids[d['path']][:12]}: {d['error']}", "warn")
    if len(done) < len(rows):
        raise RuntimeError(f"voice worker stopped after {len(done)} of {len(rows)}: {p.stderr[-300:]}")
    db.log(con, "voice", f"{len(done)} fingerprints on {done[-1].get('device', 'unknown')}")
    return len(done)


def references(con) -> list[tuple[str, str, np.ndarray]]:
    """(reciter, post, voice) of every recitation named by its own post's text."""
    rows = con.execute("SELECT reciter, item_id, voice FROM audio WHERE reciter IS NOT NULL AND voice IS NOT NULL "
                       "AND voice<>'[]' AND (reciter_source NOT LIKE ? OR reciter_source LIKE 'caption hashtag%')",
                       (f"%{SOURCE}%",)).fetchall()
    return [(r["reciter"], r["item_id"], np.asarray(json.loads(r["voice"]), np.float32)) for r in rows]


def _scores(voice: np.ndarray, item_id: str, refs, closest: int = 3) -> list[tuple[float, str]]:
    """Each post counts once, by its closest part; the audio's own post never counts."""
    best: dict[str, dict[str, float]] = {}
    for name, post, v in refs:
        if post != item_id:
            posts = best.setdefault(name, {})
            posts[post] = max(posts.get(post, -1.0), float(v @ voice))
    return sorted(((float(np.mean(sorted(p.values())[-closest:])), name) for name, p in best.items()
                   if len(p) >= MIN_POSTS), reverse=True)


def match(voice: np.ndarray, item_id: str, refs) -> tuple[str | None, str]:
    """(name, why)."""
    scores = _scores(voice, item_id, refs)
    if not scores:
        return None, "no known voices yet"
    sim, name = scores[0]
    margin = sim - (scores[1][0] if len(scores) > 1 else 0.0)
    if sim < MIN_SIM or margin < MIN_MARGIN:
        return None, f"voice not certain (nearest {sim:.2f}, margin {margin:.2f})"
    return name, f"{SOURCE} (similarity {sim:.2f}, margin {margin:.2f})"


def doubt(voice: np.ndarray, item_id: str, refs, name: str, labelled: bool = False) -> str | None:
    """Why this voice is not that of `name`, whom a caption names; None when it may be. A caption
    that says "Reciter: <name>" outright gives way only to a voice known as someone else's: old or
    rare recordings of one reciter can sound unlike the others."""
    other, why = match(voice, item_id, refs)
    if other:
        return None if other == name else f"the voice is another's: {other}, {why}"
    own = None if labelled else next((s for s, n in _scores(voice, item_id, refs, 1) if n == name), None)
    return f"the voice is unlike their other posts ({own:.2f})" if own is not None and own < OTHER_VOICE else None


def matcher(con):
    """A function audio row -> (name, why), against today's references. With a name, it gives
    the reason to doubt that name instead, or None."""
    refs = references(con)

    def by_voice(audio, named: str | None = None, labelled: bool = False):
        row = con.execute("SELECT voice FROM audio WHERE audio_id=?", (audio["audio_id"],)).fetchone()
        if not row or not row["voice"] or row["voice"] == "[]":
            return None if named else (None, "no voice fingerprint")
        voice = np.asarray(json.loads(row["voice"]), np.float32)
        return doubt(voice, audio["item_id"], refs, named, labelled) if named else match(voice, audio["item_id"], refs)
    return by_voice
