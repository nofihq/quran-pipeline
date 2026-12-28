"""Know a recording that was already processed, before the engine runs on it again.

Creators repost the same recitations, re-encoded and trimmed, so their files differ and a
checksum misses them. Each source keeps a sound fingerprint (Chromaprint, built into
ffmpeg: about 1.5 KB and 0.03 s a clip) in the `heard` table, also after its audio is gone.

Measured on the library of 21 December 2026 (631 clips): 151 were covered at least 90% by
another post and 173 at least half, and every one of those pairs was the same passage.
Below half, different passages do appear, so only a nearly complete copy counts.
"""
from __future__ import annotations

import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

import db
import intake

COVER = 0.90          # share of the new clip that must be the known recording
MAX_ERROR = 0.32      # differing bits, averaged over about 2 s
MIN_LENGTH = 40       # fingerprint values, about 5 s
VOTE_BITS = 12        # low bits ignored when looking for candidates
_POP = np.array([bin(i).count("1") for i in range(65536)], np.uint8)


def fingerprint(path: Path) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:a:0", "-ac", "1", "-ar", "11025",
                          "-f", "chromaprint", "-fp_format", "raw", "-"], check=True, capture_output=True, timeout=120).stdout
    return np.frombuffer(raw[:len(raw) // 4 * 4], np.uint32)


def remember(con, item_id: str, kind: str, prints: np.ndarray, key: str | None = None) -> None:
    """kind: recitation (processed) or held (the engine could not confirm it)."""
    con.execute("INSERT OR REPLACE INTO heard VALUES(?,?,?,?,?)",
                (key or item_id, item_id, kind, prints.astype("<u4").tobytes(), time.time()))


def backfill(con) -> int:
    """Fingerprint library audio that has none: from before this table existed, or stored just
    before a crash. Audio that no longer plays leaves the library and its post is fetched again."""
    rows = con.execute("SELECT audio_id, item_id, path FROM audio WHERE item_id NOT IN "
                       "(SELECT item_id FROM heard WHERE kind='recitation')").fetchall()
    with ThreadPoolExecutor(max_workers=4) as pool:
        prints = list(pool.map(lambda r: _try_fingerprint(Path(r["path"])), rows))
    for r, p in zip(rows, prints):
        if p is not None:
            remember(con, r["item_id"], "recitation", p, key=r["audio_id"])
        elif not con.execute("SELECT 1 FROM renders WHERE audio_id=?", (r["audio_id"],)).fetchone():
            intake.refetch(con, r["audio_id"], "does not play")
    return len(rows)


def _try_fingerprint(path: Path) -> np.ndarray | None:
    try:
        return fingerprint(path)
    except (OSError, subprocess.SubprocessError):
        return None


def _covered(new: np.ndarray, old: np.ndarray, offset: int) -> np.ndarray:
    mask = np.zeros(len(new), bool)
    a, b = max(0, -offset), min(len(new), len(old) - offset)
    if b - a >= 20:
        d = new[a:b] ^ old[a + offset:b + offset]
        error = (_POP[d & 65535].astype(float) + _POP[d >> 16]) / 32
        near = np.convolve(error, np.ones(15), "same") / np.convolve(np.ones(b - a), np.ones(15), "same")
        mask[a:b] = near < MAX_ERROR
    return mask


EDGE = 8              # fingerprint values (1 s) at either end that may differ without being more recitation


def find(con, prints: np.ndarray, item_id: str, kinds=("recitation", "held"), whole: bool = False) -> tuple[str, str] | None:
    """(item, kind) of the known post that contains this recording, else None. With `whole` the
    known recording must also reach both its ends at one alignment (a chorus or a repeated verse
    matches in many places): a longer cut may recite more words."""
    if len(prints) < MIN_LENGTH:
        return None
    rows = [r for r in con.execute("SELECT item_id, kind, prints FROM heard WHERE item_id<>?", (item_id,)) if r["kind"] in kinds]
    if not rows:
        return None
    known = [np.frombuffer(r["prints"], "<u4") for r in rows]
    values = np.concatenate(known) >> VOTE_BITS
    owner = np.repeat(np.arange(len(known)), [len(k) for k in known])
    at = np.concatenate([np.arange(len(k)) for k in known])
    order = np.argsort(values, kind="stable")
    values, owner, at = values[order], owner[order], at[order]
    q = prints >> VOTE_BITS
    lo, hi = np.searchsorted(values, q, "left"), np.searchsorted(values, q, "right")
    common = max(400, len(known))                    # a value nearly everything has says nothing
    hits = [(np.arange(a, b), t) for t, (a, b) in enumerate(zip(lo, hi)) if 0 < b - a <= common]
    if not hits:
        return None
    where = np.concatenate([h for h, _ in hits])
    when = np.repeat([t for _, t in hits], [len(h) for h, _ in hits])
    lined_up, votes = np.unique(owner[where] * (1 << 32) + (at[where] - when + (1 << 31)), return_counts=True)
    seen: dict[tuple[str, str], np.ndarray] = {}
    ends = set()                                     # known posts that reach both ends at one alignment
    for n in np.argsort(-votes, kind="stable")[:80]:
        if votes[n] < 3:
            break
        who, offset = divmod(int(lined_up[n]), 1 << 32)
        offset -= 1 << 31
        key = (rows[who]["item_id"], rows[who]["kind"])
        mask = _covered(prints, known[who], offset)
        seen[key] = seen[key] | mask if key in seen else mask     # a long post is stored in parts
        if mask.mean() >= COVER and mask[:EDGE + 1].any() and mask[-EDGE - 1:].any():
            ends.add(key)
    best = max(seen.items(), key=lambda kv: (kv[1].mean() >= COVER and kv[0][1] == "recitation", kv[1].mean()), default=None)
    if not best or best[1].mean() < COVER:
        return None
    return None if whole and best[0] not in ends else best[0]


SAME_VOICE = 0.70        # voice similarity that shows one reciter when a name is missing or differs
OTHER_VOICE = 0.55       # below it a shared name is a wrong caption: different reciters stayed under 0.55


def same_reciter(a: dict, b: dict) -> bool:
    va, vb = (json.loads(r["voice"] or "[]") for r in (a, b))
    alike = float(np.dot(va, vb)) if va and vb else None
    if a["reciter"] and a["reciter"] == b["reciter"]:
        return alike is None or alike >= OTHER_VOICE
    return alike is not None and alike >= SAME_VOICE


@lru_cache(maxsize=4096)
def _words_said(job_dir: str) -> frozenset:
    """The canonical words the recording reaches: two posts of one verse may stop at different words."""
    try:
        words = json.loads((Path(job_dir) / "alignment.json").read_text(encoding="utf-8"))["words"]
        return frozenset((w["key"], w["word"]) for w in words)
    except (OSError, ValueError, KeyError, TypeError):
        return frozenset()


def tag_repeats(con) -> int:
    """Mark audio whose reciter and verses another post in the library already has (`repeat_of`);
    compose uses only the original. Of several, the one that recites the most is the original. A
    trimmed copy of the very same recording is a repeat too, though it holds fewer verses. The
    same verses by another reciter are no repeat. Worked out afresh each time: when an original
    leaves, a repeat takes its place."""
    rows = [dict(r) for r in con.execute("SELECT audio_id, item_id, verses, job_dir, duration, reciter, voice, repeat_of FROM audio "
                                         "ORDER BY uses DESC, reciter IS NULL, created_at, audio_id")]
    for r in rows:
        r["said"] = _words_said(r["job_dir"])
    longest = db.config()["intake"]["max_seconds"]           # compose never uses a longer one, so it replaces nothing
    rows.sort(key=lambda r: (r["duration"] > longest, -len(r["said"])))
    prints: dict[str, list] = {}
    for item, raw in con.execute("SELECT item_id, prints FROM heard WHERE kind='recitation'"):
        prints.setdefault(item, []).append(np.frombuffer(raw, "<u4"))
    parts: dict[str, int] = {}
    for r in rows:
        parts[r["item_id"]] = parts.get(r["item_id"], 0) + 1
    whole = lambda r: prints[r["item_id"]][0] if parts[r["item_id"]] == 1 and len(prints.get(r["item_id"], ())) == 1 else None  # noqa: E731
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(r["verses"], []).append(r)
    tagged, skip = 0, db.config()["library"]["skip_repeats"]
    for group in groups.values():
        originals: list[dict] = []
        for a in group:
            # two excerpts of one long ayah (2:282) can have hardly a word in common
            first = next((o for o in originals if skip and o["item_id"] != a["item_id"] and len(a["said"] & o["said"]) >= min(len(a["said"]), len(o["said"])) / 2
                          and same_reciter(o, a)), None)
            if first is None:
                originals.append(a)
            repeat_of = first["audio_id"] if first else None
            tagged += first is not None
            a["now"] = repeat_of
    # Trimmed copies: only between recordings that share words, longest first.
    keep: list[dict] = []
    for a in (r for r in rows if r["now"] is None):
        mine = whole(a)
        first = next((o for o in keep if mine is not None and o["item_id"] != a["item_id"] and a["said"] <= o["said"]
                      and whole(o) is not None and _is_copy(mine, whole(o))), None) if a["said"] else None
        if first:
            a["now"] = first["audio_id"]
            tagged += 1
        else:
            keep.append(a)
    final = {r["audio_id"]: r["now"] for r in rows}
    final = {k: final.get(first) or first for k, first in final.items()}           # the original may itself be a trimmed copy
    # What an unfollowed account left is not used any more: a copy from a followed one takes its place.
    gone = {r[0] for r in con.execute("SELECT i.item_id FROM items i JOIN accounts s USING(platform,handle) WHERE s.active=0")}
    for a in rows:
        copies = [b["audio_id"] for b in rows if final[b["audio_id"]] == a["audio_id"]] if a["item_id"] in gone else []
        heir = next((b["audio_id"] for b in rows if b["audio_id"] in copies and b["item_id"] not in gone and b["duration"] <= longest), None)
        if heir:
            final.update({k: heir for k in (*copies, a["audio_id"])} | {heir: None})
    for a in rows:
        if final[a["audio_id"]] != a["repeat_of"]:
            con.execute("UPDATE audio SET repeat_of=? WHERE audio_id=?", (final[a["audio_id"]], a["audio_id"]))
    return tagged


def _is_copy(new: np.ndarray, old: np.ndarray) -> bool:
    """`new` is (nearly) all inside `old`, at one offset."""
    if len(new) < MIN_LENGTH:
        return False
    a, b = new >> VOTE_BITS, old >> VOTE_BITS
    order = np.argsort(b, kind="stable")
    lo, hi = np.searchsorted(b[order], a, "left"), np.searchsorted(b[order], a, "right")
    offsets = [order[x:y] - t for t, (x, y) in enumerate(zip(lo, hi)) if 0 < y - x <= 20]
    if not offsets:
        return False
    values, votes = np.unique(np.concatenate(offsets), return_counts=True)
    return any(votes[n] >= 3 and _covered(new, old, int(values[n])).mean() >= COVER for n in np.argsort(-votes)[:5])
