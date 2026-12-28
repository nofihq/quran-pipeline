"""Posting: which video goes where and when, and what became of it.

A video is handed to a service (buffer_api.py, youtube_api.py) for a posting time in the coming
days, and the service publishes it, also while this computer is off. Every video has the service's
own id, so what became of it is asked, never guessed.

A row in `posts` goes: pending -> scheduled -> posted. "failed" is tried again. "unsure" is not:
the service says it did not go out, or the user removed it, and a second try could be a second post.
"claimed" is one that YouTube blocks for its sound: its posting time goes to another video.

Nothing here ever stops for good. A failure is tried again, later each time, and the user is told
only when they alone can help, or when nothing has worked for two days.
"""
from __future__ import annotations

import html
import importlib
import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import requests

import db
from remote import NeedsUser, NotNow, Refused

SERVICE = {"tiktok": "buffer", "instagram": "buffer", "youtube": "youtube"}
DONE_WITH = "('draft','pending','scheduled','posted','claimed','unsure')"     # a platform is done with, or busy with, a video
OPEN = ("(state='failed' OR state='claimed' AND (SELECT COUNT(*) FROM posts c WHERE c.platform=posts.platform AND c.state='claimed' "
        "AND c.slot_at=posts.slot_at)<3)")         # its posting time is for another video: after three blocked ones it stays empty
SHORT = 56.9                   # seconds of sound that make a video of under a minute, which YouTube does not block for a claim
CLAIMS = 7 * 86400             # for so long after its time a video is looked at for a claim
PER_RUN = 3                    # videos handed to one platform in one run
LEAD = timedelta(minutes=10)   # a posting time nearer than this is posted when it has come
LOOK_AFTER = 600               # seconds after its time a video is looked for
REST = 1800, 6 * 3600          # seconds to wait after a first failure, doubled each time, up to the second
STUCK_AFTER = 2 * 86400        # nothing has worked for so long: the user should know


def _api(platform: str):
    return importlib.import_module(f"{SERVICE[platform]}_api")


def _said(e: Exception) -> str:
    """An error in words, without addresses: an upload's address is a key."""
    if isinstance(e, requests.RequestException):
        return type(e).__name__
    return _clean(str(e) if isinstance(e, (Refused, NotNow, NeedsUser)) else f"{type(e).__name__}: {e}")


def _clean(text: str) -> str:
    return re.sub(r"\S*(://|upload_id=)\S*", "(address)", text)


# ---- how it is going: one event per try, kind is "post" (handing over) or "check" (asking)

def _note(con, kind: str, platform: str, message: str, ok: bool = False, user: bool = False) -> None:
    db.log(con, f"{kind}-{platform}", ("needs you: " if user else "") + message, "info" if ok else "warn")


def _failures(con, kind: str, platform: str) -> list[tuple[float, str]]:
    """The failures since it last worked, oldest first."""
    step, now = f"{kind}-{platform}", time.time() + 60             # not a time from a wrong clock
    ok = con.execute("SELECT MAX(at) FROM events WHERE step=? AND level='info' AND at<=?", (step, now)).fetchone()[0] or 0
    return [tuple(r) for r in con.execute("SELECT at, message FROM events WHERE step=? AND level='warn' AND at>? AND at<=? ORDER BY at", (step, ok, now))]


def _resting(con, kind: str, platform: str) -> bool:
    bad = _failures(con, kind, platform)
    return bool(bad) and time.time() - bad[-1][0] < min(REST[1], REST[0] * 2 ** min(len(bad) - 1, 10)) - 300     # a tick may come early


def _nothing_new(con) -> str | None:
    """Why no new post has got through for a day of running time, over two days or more. The library lasts for
    months, so posting alone would not show it. Runs are counted, as the computer may be off for days, and there
    must be failures, as the followed accounts may just have been quiet."""
    # TikTok may answer for some accounts only: their posts still come in, but no look at all of them succeeds.
    n, first, last, why = con.execute("SELECT COUNT(*), MIN(at), MAX(at), message FROM events WHERE step='poll' AND level='error' AND message NOT LIKE '%no internet%' "
                                      "AND at>COALESCE((SELECT MAX(at) FROM events WHERE step='flow-seen' OR step='poll' AND level='info'),0)").fetchone()
    if n >= 10 and last - first > STUCK_AFTER:
        return why
    since = con.execute("SELECT MAX(at) FROM events WHERE step='flow-seen' OR step='sort' AND level='info' AND message LIKE 'tiktok:%' AND message NOT LIKE '%same recording as%' "
                        "AND message NOT LIKE '%duplicate audio%'").fetchone()[0] or 0          # known recordings need no engine
    runs, first, last = con.execute("SELECT COUNT(*), MIN(at), MAX(at) FROM events WHERE step='gc' AND level='info' AND at>?", (since,)).fetchone()
    if runs < 48 or last - first < STUCK_AFTER:
        return None
    bad = con.execute("SELECT message, at FROM events WHERE at>? AND message NOT LIKE '%no internet%' AND (step IN ('poll','prescreen','work') AND level='error' "
                      "OR step IN ('work','engine','captions') AND level='warn') ORDER BY at DESC", (since,)).fetchall()
    # one post that is gone counts once, however often it is tried; and it must still be going on
    many = len({m.split(": ")[0] if m.startswith("tiktok:") else at for m, at in bad}) >= 10
    return bad[0][0] if many and last - bad[0][1] < 86400 else None


def trouble(con) -> dict[str, str]:
    """What the user should know, by service; "following" when TikTok wants a new sign-in there, "videos"
    when there has been nothing to post for days, and "flow" when nothing new gets into the library."""
    out = dict(con.execute("SELECT 'following', reason FROM paused LIMIT 1").fetchall())
    # signed out, TikTok may show the public page and no list, without asking for a sign-in
    for levels, days, what in ((("error",), 2, "could not be read for days"), (("error", "warn"), 7, "has been read only in part for a week, so unfollows are not seen")):
        n, first, last = con.execute(
            f"SELECT COUNT(*), MIN(at), MAX(at) FROM events WHERE step='follow' AND level<>'info' AND message NOT LIKE '%ERR_INTERNET_DISCONNECTED%' AND message NOT LIKE '%ERR_NAME_NOT_RESOLVED%' AND at>COALESCE("
            f"(SELECT MAX(at) FROM events WHERE step='follow' AND level NOT IN ({','.join('?' * len(levels))})),0)", levels).fetchone()
        if n >= 5 and last - first > days * 86400:
            out.setdefault("following", f"the list of accounts you follow {what}")
    if why := _nothing_new(con):
        out["flow"] = f"nothing new has come into the library for days: {why}"
    if db.config()["publish"]["enabled"]:
        for platform in db.config()["publish"]["platforms"]:
            for kind in ("post", "check"):
                bad = _failures(con, kind, platform)
                if bad and (bad[-1][1].startswith("needs you: ") or len(bad) >= 3 and bad[-1][0] - bad[0][0] > STUCK_AFTER):
                    out.setdefault(SERVICE[platform], f"{platform}: {bad[-1][1].removeprefix('needs you: ')}")
        first, last = con.execute("SELECT MIN(at), MAX(at) FROM events WHERE step='publish' AND message LIKE '%no finished video ready' AND at>"
                                  "COALESCE((SELECT MAX(at) FROM events WHERE step LIKE 'post-%' AND level='info' AND (message LIKE '%: handed over %' OR step='post-any')),0)").fetchone()
        if first and last - first > STUCK_AFTER:
            out["videos"] = "there has been no new video to post for two days"
    return out


def online() -> bool:
    """There is internet at all. Without this an outage here would look like failing services."""
    for host in ("api.buffer.com", "www.googleapis.com"):
        try:
            socket.create_connection((host, 443), timeout=10).close()
            return True
        except OSError:
            continue
    return False


# ---- telling the user

popups = False      # only the real program (run.py) turns them on: tests and tools stay silent
NOTICE = {"buffer": ("TikTok and Instagram posting needs you", "Click to open Buffer."),
          "youtube": ("YouTube posting needs you", "Click to connect YouTube again."),
          "videos": ("No new Quran videos", "Click to see what went wrong."),
          "flow": ("The Quran flow is stuck", "Click to see what went wrong."),
          "following": ("TikTok needs you", "Click to sign in. Your following list is read again when you close that window.")}


def remind(con) -> None:
    """A desktop notification for what only the user can settle, once a day. It waits for its click in
    a unit of its own, as this run ends long before."""
    for what, reason in trouble(con).items():
        told = con.execute("SELECT MAX(at) FROM events WHERE step='remind' AND message=? AND at<=?", (what, time.time() + 60)).fetchone()[0] or 0
        if time.time() - told < 24 * 3600:
            continue
        if popups:
            unit = f"quran-flow-notice-{what}"          # one for each: while it waits, a second does not start
            try:
                shown = subprocess.run(["systemctl", "--user", "is-active", "--quiet", unit], timeout=20).returncode == 0 or subprocess.run(
                    ["systemd-run", "--user", "--collect", "--quiet", f"--unit={unit}", sys.executable,
                     str(Path(__file__).with_name("run.py")), "notice", what, reason[:200]], capture_output=True, timeout=20).returncode == 0
            except (OSError, subprocess.SubprocessError):
                shown = False                           # no desktop session; `run.py status` shows it as well
            if not shown:
                continue
        with db.tx(con):
            db.log(con, "remind", what)


def notice(con, what: str, reason: str) -> bool:
    """Show the notification and wait. True when it was clicked. One that could not be shown is tried again."""
    title, help_ = NOTICE[what]
    shown = subprocess.run(["notify-send", "-a", "Quran flow", "-A", "default=Open", "-A", "open=Open", title, f"{html.escape(reason)}\n{help_}"],
                           capture_output=True, text=True)
    if shown.returncode:
        with db.tx(con):
            con.execute("DELETE FROM events WHERE step='remind' AND message=? AND at>?", (what, time.time() - 86400))
    return shown.stdout.strip() in ("default", "open")


def pause(con, reason: str) -> None:
    """TikTok asked for the user: the following list is not read until then."""
    with db.tx(con):
        con.execute("INSERT INTO paused(platform,reason,at) VALUES('tiktok',?,?) ON CONFLICT(platform) DO NOTHING", (reason, time.time()))


def paused(con) -> bool:
    return con.execute("SELECT 1 FROM paused").fetchone() is not None


def looked_at(con, what: str) -> None:
    """The user has seen to it: try again at the next run."""
    with db.tx(con):
        if what == "following":
            con.execute("DELETE FROM paused")
        if what == "videos":
            db.log(con, "post-any", "the user has seen to it")
        if what == "flow":
            db.log(con, "flow-seen", "the user has seen to it")
        for platform, service in SERVICE.items():
            for kind in ("post", "check") if service == what else ():
                _note(con, kind, platform, "the user has seen to it", ok=True)


# ---- posting times

def due_slots(cfg: dict, now: datetime, platform: str) -> list[datetime]:
    """Slots of the last two days at or before now, newest first."""
    return sorted((s for s in _slots(cfg, now, platform, (-1, 0)) if s <= now), reverse=True)


def coming_slots(cfg: dict, now: datetime, platform: str, days: int) -> list[datetime]:
    """Slots after now and within `days`, soonest first."""
    return sorted(s for s in _slots(cfg, now, platform, range(days + 1)) if now < s <= now + timedelta(days=days))


def _slots(cfg: dict, now: datetime, platform: str, days) -> list[datetime]:
    tz = ZoneInfo(cfg["timezone"])
    today = now.astimezone(tz).date()
    return [datetime.combine(today + timedelta(days=d), datetime.strptime(t, "%H:%M").time(), tz)
            for d in days for t in cfg["publish"]["slots"].get(platform, [])]


def _missed(con, cfg: dict, platform: str, now: datetime) -> datetime | None:
    """The last posting time, when nothing went out for it: it is made up for now. Not when the computer
    was off for longer and the next one is near: no two in a row."""
    slot = next(iter(due_slots(cfg, now, platform)), None)
    if not slot or con.execute(f"SELECT 1 FROM posts WHERE platform=? AND (state NOT IN ('failed','claimed') AND (slot_at BETWEEN ? AND ? OR posted_at BETWEEN ? AND ?) "
                               f"OR slot_at=? AND NOT {OPEN})", (platform, *(slot.timestamp(), now.timestamp() + 3600) * 2, slot.timestamp())).fetchone():
        return None
    grace = timedelta(minutes=cfg["publish"]["missed_slot_grace_minutes"])
    if now - slot > grace and coming_slots(cfg, now, platform, 2)[0] - now < grace:
        return None
    return slot


def _next_free(con, cfg: dict, platform: str, now: datetime) -> datetime | None:
    """The soonest posting time of the coming days that has no video yet."""
    taken = {round(r[0]) for r in con.execute(f"SELECT slot_at FROM posts WHERE platform=? AND NOT {OPEN} AND slot_at>?",
                                              (platform, now.timestamp()))}
    if len(taken) >= getattr(_api(platform), "QUEUE", 1000):
        return None
    return next((s for s in coming_slots(cfg, now, platform, cfg["publish"]["schedule_days"])
                 if s >= now + LEAD and round(s.timestamp()) not in taken), None)


# ---- one run

def step_publish(con) -> list[dict]:
    """Ask what became of earlier videos, then hand over new ones. One platform never holds up another."""
    cfg = db.config()
    made: list[dict] = []
    if not cfg["publish"]["enabled"]:
        return made
    if not online():
        db.log(con, "publish", "no internet; trying again next time", "warn")
        return made
    for platform in cfg["publish"]["platforms"]:
        try:
            if not _resting(con, "check", platform):
                _settle(con, platform)
            for _ in range(PER_RUN):
                now = datetime.now(ZoneInfo(cfg["timezone"]))       # the one before may have taken long, or slept
                if _resting(con, "post", platform):
                    break
                missed = _missed(con, cfg, platform, now)
                slot = missed or _next_free(con, cfg, platform, now)
                row = _next_video(con, platform, slot) if slot else None
                if not row:
                    if slot:
                        db.log(con, "publish", f"{platform} {slot:%d %b %H:%M}: no finished video ready", "warn" if missed else "info")
                    break
                made.append(_hand_over(con, cfg, platform, _named(con, dict(row)), slot, now=bool(missed)))
        except Exception as e:  # noqa: BLE001 - the other platforms go on
            _note(con, "post", platform, _said(e))
    return made


def _named(con, render: dict) -> dict:
    """The caption as the library knows it now: the reciter may have been found, or found wrong, since the video
    was made. Not while an upload is unsettled, which is known again by its caption."""
    import compose
    import stock
    audio = con.execute("SELECT * FROM audio WHERE audio_id=?", (render["audio_id"],)).fetchone()
    if not audio or con.execute("SELECT 1 FROM posts WHERE render_id=? AND state='pending'", (render["render_id"],)).fetchone():
        return render
    now = compose.caption(dict(audio), stock.credits(con, json.loads(render["backgrounds"])))
    if now != render["caption"]:
        with db.tx(con):
            con.execute("UPDATE renders SET caption=? WHERE render_id=?", (now, render["render_id"]))
    return {**render, "caption": now}


def _hand_over(con, cfg: dict, platform: str, render: dict, slot: datetime, now: bool) -> dict:
    """Give one video to its service, for `slot` or for right now."""
    key, started = (render["render_id"], platform), time.time()
    with db.tx(con):
        con.execute("INSERT INTO posts(render_id,platform,state,slot_at) VALUES(?,?,'pending',?) ON CONFLICT(render_id,platform) DO UPDATE SET "
                    "state='pending',slot_at=excluded.slot_at,error=NULL,clicked_at=NULL,remote_id=NULL,remote_url=NULL,posted_at=NULL", (*key, slot.timestamp()))
    sent = False

    def sending(upload: str) -> None:
        """Right before the request that can publish. On record first, should the power go."""
        nonlocal sent
        if (time.time() - started > 3600) if now else (slot.timestamp() - time.time() < 60):       # the computer slept
            raise NotNow("the posting time passed during the upload")
        with db.tx(con):
            con.execute("UPDATE posts SET clicked_at=?, remote_id=? WHERE render_id=? AND platform=?", (time.time(), upload, *key))
        sent = True

    try:
        with awake(), _shaped(platform, Path(render["path"])) as video:
            with db.tx(con):
                con.execute("UPDATE posts SET sent_bytes=? WHERE render_id=? AND platform=?", (video.stat().st_size, *key))
            remote = _api(platform).publish(platform, video, render["caption"], None if now else slot, cover(video, render["duration"]), sending,
                                            **cfg["publish"].get(platform, {}))
        state, error, tries, user = "scheduled", None, 0, False
    except Refused as e:                       # about this video: after three it goes last
        state, error, tries, user = "failed", _said(e), 1, False
    except (NotNow, NeedsUser) as e:           # about the service
        state, error, tries, user = "failed", _said(e), 0, isinstance(e, NeedsUser)
    except Exception as e:  # noqa: BLE001 - after the request it may be out: _settle finds out
        state, error, tries, user = "pending" if sent else "failed", _said(e), 0, False
    with db.tx(con):
        con.execute("UPDATE posts SET state=?, error=?, attempts=attempts+?, remote_id=? WHERE render_id=? AND platform=?" if state == "scheduled" else
                    "UPDATE posts SET state=?, error=?, attempts=attempts+? WHERE render_id=? AND platform=?",
                    (state, error, tries, *((remote,) if state == "scheduled" else ()), *key))
        _finish(con, render["render_id"])
        _note(con, "post", platform, f"{render['render_id']}: " + (f"handed over for {'now' if now else f'{slot:%d %b %H:%M}'}" if state == "scheduled" else error),
              ok=state == "scheduled", user=user)
    return {"platform": platform, "render": render["render_id"], "state": state, "error": error}


@contextmanager
def _shaped(platform: str, video: Path):
    """The file as this platform wants it. YouTube makes Shorts of upright and square videos only: a
    landscape one becomes an ordinary video that the Shorts feed never shows."""
    import media
    if platform != "youtube" or (size := media.probe(video)["video"])[0] <= size[1]:
        yield video
        return
    (db.DATA / "work").mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=db.DATA / "work", prefix="upright-") as d:
        try:
            media.upright(video, copy := Path(d) / video.name)
        except (RuntimeError, OSError, subprocess.SubprocessError) as e:      # it must not hold up the others
            raise Refused(f"no upright copy of {video.name}: {e}") from e
        yield copy


def _settle(con, platform: str) -> None:
    """What became of the videos handed over: those whose answer never came, and those whose time has come."""
    api, now = _api(platform), time.time()
    with db.tx(con):                           # the run lock is held: one without a request was cut off before it
        con.execute("UPDATE posts SET state='failed', error='interrupted before it was sent' WHERE platform=? AND state='pending' AND clicked_at IS NULL", (platform,))
    if platform == "youtube":
        _free_blocked(con, api)
    rows = con.execute("SELECT p.*, r.caption, r.bytes FROM posts p JOIN renders r USING(render_id) WHERE p.platform=? AND "
                       "(p.state='pending' OR p.state='scheduled' AND p.slot_at<?) ORDER BY p.slot_at", (platform, now - LOOK_AFTER)).fetchall()
    for r in rows:
        key = (r["render_id"], platform)
        late = now - (r["clicked_at"] if r["state"] == "pending" else r["slot_at"]) > 7 * 86400
        try:
            if r["state"] == "pending":
                known = {k[0] for k in con.execute("SELECT remote_id FROM posts WHERE platform=? AND remote_id IS NOT NULL", (platform,))}
                remote = api.find(r["remote_id"], r["sent_bytes"] or r["bytes"]) if platform == "youtube" else \
                    api.find(platform, r["remote_id"], r["caption"], r["clicked_at"], known)
                if not remote and now - r["clicked_at"] < 900:
                    continue                   # it may still turn up
                state, note = ("scheduled", remote) if remote else ("failed", "it never arrived")
            else:
                state, note = api.state(r["remote_id"])
                if state == "scheduled" and late:
                    state, note = "gone", "still not public a week after its time"
                elif state == "scheduled":
                    if now - r["slot_at"] > 6 * 3600:
                        _note(con, "check", platform, f"{r['render_id']}: its time has passed, but it is not public")
                    continue
        except NeedsUser as e:
            return _note(con, "check", platform, _said(e), user=True)
        except Exception as e:  # noqa: BLE001 - asked again
            _note(con, "check", platform, f"{r['render_id']}: {_said(e)}")
            if late:
                state, note = "gone", "no answer in a week"
            elif isinstance(e, NotNow):        # no use asking about the others
                return
            else:
                continue
        with db.tx(con):
            if state != "posted" and state != "scheduled":
                note = _clean(note)
            if state == "posted":
                con.execute("UPDATE posts SET state='posted', posted_at=slot_at, remote_url=? WHERE render_id=? AND platform=?", (note, *key))
            elif state == "scheduled":
                con.execute("UPDATE posts SET state='scheduled', remote_id=?, error=NULL WHERE render_id=? AND platform=?", (note, *key))
            elif r["state"] == "pending" and state == "failed":
                con.execute("UPDATE posts SET state='failed', error=? WHERE render_id=? AND platform=?", (note, *key))
            else:
                con.execute("UPDATE posts SET state='unsure', posted_at=slot_at, error=? WHERE render_id=? AND platform=?", (note, *key))
            _finish(con, r["render_id"])
            _note(con, "check", platform, f"{r['render_id']}: {state}" + ("" if state in ("posted", "scheduled") else f" {note}"), ok=state in ("posted", "scheduled") or r["state"] == "pending" and state == "failed")
            if r["state"] == "pending" and state == "scheduled":
                _note(con, "post", platform, f"{r['render_id']}: handed over after all", ok=True)


def _free_blocked(con, api) -> None:
    """YouTube looks for claimed sound after the upload, and blocks a Short of over a minute for any claim."""
    waiting = dict(con.execute("SELECT remote_id, render_id FROM posts WHERE platform='youtube' AND remote_id IS NOT NULL "
                               "AND (state='scheduled' OR state='posted' AND slot_at>?)", (time.time() - CLAIMS,)).fetchall())
    try:
        blocked = api.blocked(list(waiting)) if waiting else []
    except Exception as e:  # noqa: BLE001 - asked again
        return _note(con, "check", "youtube", _said(e), user=isinstance(e, NeedsUser))
    for video in blocked:
        with db.tx(con):
            con.execute("UPDATE posts SET state='claimed', error='blocked for its sound', posted_at=COALESCE(posted_at,?) WHERE render_id=? AND platform='youtube'",
                        (time.time(), waiting[video]))
            _finish(con, waiting[video])
            _note(con, "check", "youtube", f"{waiting[video]}: {video} is blocked for its sound; its posting time is for another video", ok=True)


def _finish(con, render_id: str) -> None:
    """A video every platform is done with has done its work."""
    if all(con.execute("SELECT 1 FROM posts WHERE render_id=? AND platform=? AND state IN ('scheduled','posted','claimed','unsure')",
                       (render_id, p)).fetchone() for p in db.config()["publish"]["platforms"]):
        con.execute("UPDATE renders SET state='posted', done_at=? WHERE render_id=? AND state='ready'", (time.time(), render_id))


def _next_video(con, platform: str, slot: datetime):
    """The oldest finished video this platform does not have, whole and unchanged. Those it refused three
    times go last, in turn. A repeat of what it showed lately is not used. Where one was blocked, one that
    cannot be goes first."""
    import compose
    import media
    rows = con.execute("SELECT * FROM renders r WHERE state='ready' AND render_id NOT IN "
                       f"(SELECT render_id FROM posts WHERE platform=? AND state IN {DONE_WITH}) ORDER BY COALESCE((SELECT MAX(p.attempts-2,0) FROM posts p "
                       "WHERE p.render_id=r.render_id AND p.platform=?),0), r.duration>? AND EXISTS (SELECT 1 FROM posts p WHERE p.platform=? AND p.state='claimed' AND p.slot_at=?), "
                       "created_at", (platform, platform, SHORT, platform, slot.timestamp())).fetchall()
    cool = time.time() - db.config()["library"]["audio_cooldown_days"] * 86400
    shown = db.recitals(con, "r.render_id IN (SELECT render_id FROM posts WHERE platform=? AND state IN ('posted','unsure','scheduled') AND COALESCE(posted_at,slot_at)>=?)",
                        (platform, cool))
    claimed = db.recitals(con, "r.render_id IN (SELECT render_id FROM posts WHERE platform=? AND state='claimed' AND remote_id IS NOT NULL)", (platform,))      # not those only skipped here
    for row in rows:
        audio = con.execute("SELECT * FROM audio WHERE audio_id=?", (row["audio_id"],)).fetchone()
        if audio and row["duration"] > SHORT and any(compose.same_recitation(dict(audio), c) for c in claimed):       # it would be blocked too
            with db.tx(con):
                con.execute("INSERT INTO posts(render_id,platform,state,error,posted_at) VALUES(?,?,'claimed','blocked before for its sound',?) ON CONFLICT(render_id,platform) "
                            "DO UPDATE SET state='claimed',error=excluded.error,posted_at=excluded.posted_at,slot_at=NULL,remote_id=NULL", (row["render_id"], platform, time.time()))
                _finish(con, row["render_id"])
            continue
        if audio and any(compose.same_recitation(dict(audio), c) for c in shown):
            if not con.execute("SELECT 1 FROM posts WHERE render_id=? AND state<>'failed'", (row["render_id"],)).fetchone():
                with db.tx(con):
                    con.execute("UPDATE renders SET state='failed' WHERE render_id=?", (row["render_id"],))
                    db.log(con, "publish", f"{row['render_id']}: the same recitation was just posted; not used")
                Path(row["path"]).unlink(missing_ok=True)
            continue
        path = Path(row["path"])
        try:
            if row["sha256"] and path.stat().st_size == row["bytes"] and media.sha256(path) == row["sha256"]:
                return row
        except OSError:                        # missing, or not readable: the next one
            pass
        with db.tx(con):
            con.execute("UPDATE renders SET state='failed' WHERE render_id=?", (row["render_id"],))
            db.log(con, "publish", f"{row['render_id']}: missing MP4 or unverified checksum", "error")
    return None


def videos_wanted(con, cfg) -> int:
    """How many to make so that every platform has a full buffer. One platform that is stuck must not
    starve the others, nor pile up videos without end."""
    ready = con.execute("SELECT COUNT(*) FROM renders WHERE state='ready' AND render_id NOT IN (SELECT render_id FROM posts WHERE state='claimed')").fetchone()[0]
    left = min((con.execute("SELECT COUNT(*) FROM renders WHERE state='ready' AND render_id NOT IN "
                            f"(SELECT render_id FROM posts WHERE platform=? AND (state IN {DONE_WITH} OR attempts>=3))", (p,)).fetchone()[0]
                for p in cfg["publish"]["platforms"]), default=ready)
    return max(0, min(cfg["buffer_ready_posts"] - left, 4 * cfg["buffer_ready_posts"] - ready))


@contextmanager
def awake():
    """Ask the computer not to go to sleep during an upload. Refused or not available: go on without."""
    try:
        hold = subprocess.Popen(["systemd-inhibit", "--what=sleep", "--who=Quran flow", "--why=Posting a video", "sleep", "3600"],
                                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    except OSError:
        hold = None
    try:
        yield
    finally:
        if hold:
            try:
                os.killpg(hold.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            hold.wait()


def cover(video: Path, duration: float) -> int:
    """The brightest, clearest of nine moments, in milliseconds (brightness times contrast: a cross-fade
    is bright but flat). The video opens on black, which would otherwise be its cover."""
    best, level = 0, -1.0
    for t in np.linspace(0.12, 0.75, 9) * duration:
        raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{t:.2f}", "-i", str(video), "-frames:v", "1",
                              "-vf", "scale=64:64,format=gray", "-f", "rawvideo", "-"], capture_output=True, timeout=60).stdout
        gray = np.frombuffer(raw, np.uint8)
        if raw and (score := float(gray.mean() * gray.std())) > level:
            best, level = round(t * 1000), score
    if level < 0:
        raise Refused(f"no readable picture in {video.name}")
    return best
