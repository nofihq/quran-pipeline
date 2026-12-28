"""Read each picture's look with CLIP (scripts/flow/vibe.py, GPU), one batch per tick.

Nothing is rejected for what it shows: people, crowds, mosques, animals and scenery
are all fine (the user's rule, 2026-12-20). Only burned-in text rules a picture out,
and that is decided by the text detector (screen.py), never by CLIP. A clip that lies
on its side is not used either: it stays in the library with judged=2.

  backgrounds   the look is stored, for matching and for joining alike clips
  own pictures  marked ready once their look is stored
  recitations   the look of the video the creator first paired the recitation
                with (text painted out) becomes the recitation's look: compose
                picks backgrounds that look like it
  covers        posts from background accounts are checked on their cover image
                first; a cover with burned-in text is never downloaded
"""
from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

import db
import intake
import media
import screen

VIBE = [str(db.ROOT / ".venv" / "bin" / "python"), str(db.ROOT / "scripts" / "flow" / "vibe.py")]
FRAMES = db.DATA / "vibeframes"
COVERS = db.DATA / "covers"
COVER_RETRY_S = 24 * 3600


def run_vibe(entries: list) -> dict[str, dict]:
    if not entries:
        return {}
    out = subprocess.run(VIBE, input=json.dumps(entries), capture_output=True, text=True, timeout=3600,
                         cwd=db.ROOT)
    if out.returncode:
        raise RuntimeError(f"vibe.py failed: {out.stderr.strip()[-600:]}")
    return {r["path"]: r for r in json.loads(out.stdout)}


def keep_frames(src: Path, key: str) -> None:
    """Text-free frames of a post's original visuals, kept until the next judge batch."""
    screen.clean_frames(src, FRAMES / key, 4)


def sideways(embedding: list, size: tuple) -> bool:
    """An upright clip that was filmed lying on its side (about 1 in 100)."""
    turned = json.loads((db.ROOT / "config" / "sideways.json").read_text(encoding="utf-8"))
    return bool(size[0] and size[1] and size[0] < size[1] and np.dot(turned["weights"], embedding) + turned["bias"] > turned["over"])


def _vibe_record(r: dict, source: str, grade: dict | None = None) -> str:
    return json.dumps({k: r[k] for k in ("scenery", "steady", "vibe", "vibes", "top", "embedding")} |
                      {"source": source} | ({"grade": grade} if grade else {}))


def grade_of(images: list[str]) -> dict:
    """Brightness and colours of a post's text-free frames."""
    small = [cv2.resize(cv2.imread(str(p)), (32, 56), interpolation=cv2.INTER_AREA)[..., ::-1] for p in images]
    return media.colour_grade(np.stack(small))


def step(con, cover_limit: int = 40) -> dict:
    """One CLIP batch: pending backgrounds, own pictures, recitation vibes, and covers for older
    recitations whose original video is gone."""
    entries, meta = [], {}
    sizes = {}
    for b in con.execute("SELECT bg_id, path, width, height FROM backgrounds WHERE judged=0").fetchall():
        entries.append(b["path"])
        sizes[b["bg_id"]] = (b["width"], b["height"])
        meta[b["path"]] = ("bg", b["bg_id"])
    for a in con.execute("SELECT audio_id, own_picture FROM audio WHERE own_picture IS NOT NULL "
                         "AND own_judged=0").fetchall():
        entries.append(a["own_picture"])
        meta[a["own_picture"]] = ("own", a["audio_id"])
    missing = []
    cfg = db.config()
    ignore = [cfg["tiktok_self"], *cfg["intake"].get("ignore_accounts", [])]
    for a in con.execute("SELECT a.audio_id, i.url FROM audio a JOIN items i USING(item_id) "
                         "JOIN accounts s USING(platform,handle) WHERE a.vibe IS NULL AND s.active=1 "
                         "AND i.state='sorted' AND i.handle NOT IN (SELECT value FROM json_each(?)) "
                         "ORDER BY RANDOM()", (json.dumps(ignore),)).fetchall():
        key = f"a-{a['audio_id'][:16]}"
        if not (FRAMES / key).exists() and len(missing) < cover_limit:
            missing.append((key, a["url"]))
    # A post without a cover today is asked again tomorrow, not every tick.
    asked = con.execute("SELECT MAX(at) FROM events WHERE step='covers' AND at<=?", (time.time() + 60,)).fetchone()[0] or 0
    if time.time() - asked < COVER_RETRY_S:
        missing = []
    try:
        covers = intake.fetch_covers(list(dict.fromkeys(u for _, u in missing)), COVERS)
    except (OSError, subprocess.SubprocessError) as exc:
        db.log(con, "judge", f"optional covers unavailable: {type(exc).__name__}", "warn")
        covers = {}
    if lost := sum(url not in covers for _, url in missing):
        db.log(con, "covers", f"no cover for {lost} recitations; asked again in a day")
    for k, url in missing:
        if url not in covers:
            continue
        try:
            frame = screen.paint_out_text(_read(covers[url]))
            (FRAMES / k).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(FRAMES / k / "00.png"), frame)
        except (ValueError, cv2.error):
            db.log(con, "judge", f"bad optional cover for {k}", "warn")
    for d in sorted(FRAMES.glob("a-*")) if FRAMES.exists() else []:
        imgs = sorted(str(p) for p in d.glob("*.png"))
        if imgs:
            entries.append({"id": d.name, "images": imgs})
            meta[d.name] = ("audio", d.name[2:])
    results = run_vibe(entries)
    counts = {"backgrounds": 0, "own pictures": 0, "recitation looks": 0, "errors": 0}
    for key, (kind, ident) in meta.items():
        r = results.get(key)
        if r is None:
            continue
        if "error" in r:
            counts["errors"] += 1
            with db.tx(con):
                db.log(con, "judge", f"{kind} {ident}: {r['error']}", "warn")
            if kind == "audio":
                shutil.rmtree(FRAMES / key, ignore_errors=True)
            continue
        with db.tx(con):
            if kind == "bg":
                turned = sideways(r["embedding"], sizes[ident])
                con.execute("UPDATE backgrounds SET judged=?, vibe=? WHERE bg_id=?", (2 if turned else 1, _vibe_record(r, "clip"), ident))
                if turned:
                    db.log(con, "judge", f"background {ident} lies on its side; not used")
                counts["backgrounds"] += 1
            elif kind == "own":
                size = media.probe(Path(key))["video"]
                con.execute("UPDATE audio SET own_judged=1 WHERE audio_id=?", (ident,))
                if sideways(r["embedding"], size):          # backgrounds stand in
                    con.execute("UPDATE audio SET own_picture=NULL, bytes=bytes-? WHERE audio_id=?", (Path(key).stat().st_size, ident))
                    Path(key).unlink()
                    db.log(con, "judge", f"the picture of {ident[:12]} lies on its side; not used")
                counts["own pictures"] += 1
            else:
                row = con.execute("SELECT audio_id FROM audio WHERE audio_id LIKE ?", (ident + "%",)).fetchone()
                if row:
                    grade = grade_of(sorted((FRAMES / key).glob("*.png")))
                    con.execute("UPDATE audio SET vibe=? WHERE audio_id=?",
                                (_vibe_record(r, "post", grade), row["audio_id"]))
                    counts["recitation looks"] += 1
        if kind == "audio":
            shutil.rmtree(FRAMES / key, ignore_errors=True)
    shutil.rmtree(COVERS, ignore_errors=True)
    return counts


def prescreen(con, limit: int = 40) -> dict:
    """Check covers of listed posts from background accounts before anything is downloaded:
    a cover with a centred caption means the post is skipped."""
    cfg = db.config()
    ignore = [cfg["tiktok_self"], *cfg["intake"].get("ignore_accounts", [])]
    rows = con.execute("SELECT i.item_id, i.url FROM items i JOIN accounts a ON a.platform=i.platform AND "
                       "a.handle=i.handle WHERE i.state='listed' AND a.active=1 AND a.role='background' "
                       "AND i.cover IS NULL AND i.next_try_at<=? AND i.handle NOT IN (SELECT value FROM json_each(?)) "
                       "ORDER BY i.posted_at DESC LIMIT ?",
                       (time.time(), json.dumps(ignore), limit)).fetchall()
    if not rows:
        return {}
    try:
        covers = intake.fetch_covers([r["url"] for r in rows], COVERS)
    except (OSError, subprocess.SubprocessError) as exc:
        db.log(con, "prescreen", f"covers unavailable: {type(exc).__name__}", "warn")
        covers = {}
    counts = {"ok": 0, "text": 0}
    for r in rows:
        path = covers.get(r["url"])
        try:
            text = screen.caption_on(_read(path)) if path else None
        except (ValueError, cv2.error):
            text = None
        if text is None:
            # A missing thumbnail must not block the queue or approve a
            # picture. The full per-frame text gate still runs after download.
            con.execute("UPDATE items SET cover='unavailable' WHERE item_id=?", (r["item_id"],))
            counts["unavailable"] = counts.get("unavailable", 0) + 1
            continue
        with db.tx(con):
            if text and cfg["sorting"]["refuse_text_on_screen"]:
                con.execute("UPDATE items SET cover='text', state='skipped', kind='none', reason='cover shows text' "
                            "WHERE item_id=?", (r["item_id"],))
            else:
                con.execute("UPDATE items SET cover='ok' WHERE item_id=?", (r["item_id"],))
        counts["text" if text and cfg["sorting"]["refuse_text_on_screen"] else "ok"] += 1
    shutil.rmtree(COVERS, ignore_errors=True)
    return counts


def _read(path: Path):
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError("cover did not decode")
    h, w = img.shape[:2]
    k = screen.FRAME_WIDTH / min(w, h)                 # shorter side to FRAME_WIDTH, as for videos
    return cv2.resize(img, (round(w * k / 2) * 2, round(h * k / 2) * 2))

