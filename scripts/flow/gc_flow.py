"""Keep the flow under its storage cap (config storage_cap_gb, default 10 GB).

Counted: the library (audio, engine jobs, pictures, backgrounds), finished videos,
review/ and leftover downloads. Not counted: models, the engine's evaluation data,
the browser profile and the database.

Order of removal:
1. leftover downloads and work files older than a day, judge frames and browser screenshots after a week,
   cached comments after 120 days (first, and without the database: it is what makes room on a full disk);
2. finished videos every platform is done with, after posted_keep_days (0: at once);
   backgrounds that were used and are older than background_keep_days, while at least
   background_keep_at_least remain;
3. review/ beyond review_cap_gb, oldest first;
4. while still over the cap: backgrounds and then audio that have been used the most (and longest
   ago), then repeats; then the oldest unused ones, while plenty are left, so that new posts always
   find room; never one in a ready video or draft.
"""
from __future__ import annotations

import shutil
import time
from pathlib import Path

import db

GB = 1024 ** 3
AUDIO_KEEP = 200       # unused recitations are never removed below this many (over three months of posts)


def _size(p: Path) -> int:
    if not p.exists():
        return 0
    if p.is_file():
        return p.stat().st_size
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def usage() -> dict:
    parts = {"library": db.DATA / "library", "jobs": db.DATA / "jobs", "ready": db.DATA / "ready",
             "review": db.ROOT / "review", "downloads": db.DATA / "downloads", "work": db.DATA / "work",
             "judge": db.DATA / "vibeframes", "comments": db.DATA / "comments",
             "covers": db.DATA / "covers", "screens": db.DATA / "screens"}
    sizes = {k: _size(v) for k, v in parts.items()}
    sizes["total"] = sum(sizes.values())
    return sizes


def collect(con) -> dict:
    cfg = db.config()
    cap = cfg["storage_cap_gb"] * GB
    now = time.time()
    removed = []
    # The tick lock excludes active workers. Listed items can be waiting for
    # storage themselves, so their stale scratch files must also expire.
    for folder, days in ((db.DATA / "downloads", 1), (db.DATA / "work", 1), (db.DATA / "covers", 1),
                         (db.DATA / "vibeframes", 7), (db.DATA / "screens", 7), (db.DATA / "comments", 120)):
        for p in folder.glob("*") if folder.exists() else []:
            if now - p.stat().st_mtime > days * 86400:
                shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)
                removed.append(str(p))
    # A finished video whose record a full disk or a crash prevented: nothing would ever post or remove it.
    known = {r[0] for r in con.execute("SELECT path FROM renders")}
    for p in (db.DATA / "ready").glob("*.mp4"):
        if str(p) not in known and now - p.stat().st_mtime > 86400:
            p.unlink(missing_ok=True)
            removed.append(str(p))
    # A video one platform never took (its service is stuck) counts as finished
    # two weeks after another posted it, or earlier when more than two buffers of such videos wait:
    # they must not take the room of new ones for the platforms that do post. One whose
    # upload nobody saw end keeps its file until the user has settled it.
    ran = cfg["publish"]["platforms"]
    unsettled = "(SELECT render_id FROM posts WHERE state='pending')"
    waiting = [r[0] for r in con.execute(
        f"SELECT render_id FROM renders r WHERE state='ready' AND render_id NOT IN {unsettled} AND (EXISTS (SELECT 1 FROM posts p WHERE p.render_id=r.render_id "
        f"AND p.state IN ('posted','unsure') AND p.platform IN ({','.join('?' * len(ran))})) OR (SELECT COUNT(*) FROM posts p WHERE p.render_id=r.render_id "
        f"AND p.attempts>=3 AND p.platform IN ({','.join('?' * len(ran))}))=?) ORDER BY created_at DESC", (*ran, *ran, len(ran) or -1))]
    with db.tx(con):
        con.execute(f"UPDATE renders SET state='posted', done_at=? WHERE state='ready' AND render_id NOT IN {unsettled} AND render_id IN "
                    "(SELECT render_id FROM posts WHERE state IN ('posted','unsure') AND posted_at<?)", (now, now - cfg["publish"]["give_up_days"] * 86400))
        for render_id in waiting[2 * cfg["buffer_ready_posts"]:]:
            con.execute("UPDATE renders SET state='posted', done_at=? WHERE render_id=?", (now, render_id))
    # 2. posted videos past their keep window
    for r in con.execute("SELECT render_id, path FROM renders WHERE state='posted' AND done_at<=?",
                         (now - cfg["posted_keep_days"] * 86400,)).fetchall():
        Path(r["path"]).unlink(missing_ok=True)
        with db.tx(con):
            con.execute("UPDATE renders SET state='expired', bytes=0 WHERE render_id=?", (r["render_id"],))
        removed.append(r["path"])
    # Used backgrounds make room for the new ones that keep coming, while plenty are left.
    lib = cfg["library"]
    spare = con.execute("SELECT COUNT(*) FROM backgrounds").fetchone()[0] - lib["background_keep_at_least"]
    for bg in con.execute("SELECT bg_id, path FROM backgrounds WHERE uses>0 AND created_at<? AND bg_id NOT IN "
                          "(SELECT j.value FROM renders r, json_each(r.backgrounds) j WHERE r.state IN ('ready','draft')) "
                          "ORDER BY created_at LIMIT ?", (now - lib["background_keep_days"] * 86400, max(0, spare))).fetchall():
        Path(bg["path"]).unlink(missing_ok=True)
        with db.tx(con):
            con.execute("DELETE FROM backgrounds WHERE bg_id=?", (bg["bg_id"],))
        removed.append(bg["path"])
    # 3. review cap
    review_cap = cfg["review_cap_gb"] * GB
    rows = con.execute("SELECT item_id, path, bytes FROM review ORDER BY created_at").fetchall()
    total = sum(r["bytes"] for r in rows)
    for r in rows:
        if total <= review_cap:
            break
        shutil.rmtree(r["path"], ignore_errors=True)
        total -= r["bytes"]
        with db.tx(con):
            con.execute("DELETE FROM review WHERE item_id=?", (r["item_id"],))
        removed.append(r["path"])
    # 4. library eviction while over the cap
    total = usage()["total"]
    room = 0.95 * cap if total > cap else cap        # some room, or the next tick is full after one post
    while total > room:
        bg = con.execute("SELECT bg_id, path FROM backgrounds WHERE uses>0 AND bg_id NOT IN "
                         "(SELECT j.value FROM renders r, json_each(r.backgrounds) j WHERE r.state IN ('ready','draft')) "
                         "ORDER BY uses DESC, last_used_at LIMIT 1").fetchone()
        au = con.execute("SELECT audio_id, path, job_dir, own_picture FROM audio "
                         "WHERE (uses>0 OR repeat_of IS NOT NULL) AND audio_id NOT IN "
                         "(SELECT audio_id FROM renders WHERE state IN ('ready','draft')) "
                         "ORDER BY repeat_of IS NULL, uses DESC, last_used_at LIMIT 1").fetchone()
        if not bg and not au and con.execute("SELECT COUNT(*) FROM backgrounds").fetchone()[0] > 2 * lib["background_keep_at_least"]:
            bg = con.execute("SELECT bg_id, path FROM backgrounds WHERE uses=0 ORDER BY created_at LIMIT 1").fetchone()
        if not bg and not au and con.execute("SELECT COUNT(*) FROM audio").fetchone()[0] > AUDIO_KEEP:
            au = con.execute("SELECT audio_id, path, job_dir, own_picture FROM audio WHERE uses=0 AND audio_id NOT IN "
                             "(SELECT audio_id FROM renders WHERE state IN ('ready','draft')) ORDER BY created_at LIMIT 1").fetchone()
        if bg:
            total -= _size(Path(bg["path"]))
            Path(bg["path"]).unlink(missing_ok=True)
            with db.tx(con):
                con.execute("DELETE FROM backgrounds WHERE bg_id=?", (bg["bg_id"],))
            removed.append(bg["path"])
        elif au:
            total -= _size(Path(au["job_dir"]))
            for p in (au["path"], au["own_picture"]):
                if p:
                    total -= _size(Path(p))
                    Path(p).unlink(missing_ok=True)
            shutil.rmtree(au["job_dir"], ignore_errors=True)
            with db.tx(con):
                db.forget_audio(con, au["audio_id"])
            removed.append(au["path"])
        else:
            with db.tx(con):
                db.log(con, "gc", f"over the {cfg['storage_cap_gb']} GB cap with nothing used left to remove", "warn")
            break
    with db.tx(con):
        u = usage()
        db.log(con, "gc", f"{len(removed)} removed; flow storage {u['total'] / GB:.2f} GB of "
               f"{cfg['storage_cap_gb']} GB")
    return {"removed": removed, "usage": u}
