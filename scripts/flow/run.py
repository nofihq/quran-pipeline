#!/usr/bin/env python3
"""The unattended flow: followed TikTok accounts -> library -> finished videos -> posts.

  .venv-flow/bin/python scripts/flow/run.py tick          # everything that is due (the timer runs this)
  .venv-flow/bin/python scripts/flow/run.py status
  .venv-flow/bin/python scripts/flow/run.py follow | poll [HANDLE..] | stock | work [N] | reciters | compose [N]
                                            | publish | gc | login [PLATFORM]
  .venv-flow/bin/python scripts/flow/run.py connect buffer | connect youtube [FILE]

`tick` is safe to run at any time and as often as wanted: one run at a time (a
lock), every step resumes from the database, and a step that fails is logged and
retried later without stopping the others. After sleep or shutdown the next tick
catches up: polls reach back to posts already known, and of the publishing slots
that were missed only the last is made up for, unless the next one is less than
missed_slot_grace_minutes away.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import random
import shutil
import sqlite3
import subprocess
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import db  # noqa: E402

LOCK = db.DATA / "tick.lock"
DOWNLOAD_THREADS = 4    # posts fetched ahead while the engine works
BATCH = 8
WORK_BUDGET_S = 40 * 60        # one tick sorts downloads for at most this long


FREE_DISK = 5 * 1024 ** 3      # nothing is downloaded with less room than this on the disk
STOP_AFTER_FAILURES = 6        # posts in a row: the internet or the graphics card is the problem, not the posts


def _failed(con, step: str) -> float:
    row = con.execute("SELECT MAX(at) FROM events WHERE step=? AND level='error' AND at<=?", (step, time.time() + 60)).fetchone()
    return row[0] or 0.0


def _last(con, step: str) -> float:
    # A time still to come was written while the clock was wrong; it must not hold the step back.
    row = con.execute("SELECT MAX(at) FROM events WHERE step=? AND level='info' AND at<=?", (step, time.time() + 60)).fetchone()
    return row[0] or 0.0


def _tried(con, step: str) -> float:
    """The last time a step ran at all, however it ended."""
    row = con.execute("SELECT MAX(at) FROM events WHERE step=? AND at<=?", (step, time.time() + 60)).fetchone()
    return row[0] or 0.0


def step_follow(con) -> None:
    import intake
    intake.load_config_accounts(con)
    if db.config()["tiktok_self"]:
        intake.sync_following(con)
    elif con.execute("SELECT 1 FROM accounts WHERE active=1 AND source='config'").fetchone():
        db.log(con, "follow", "no tiktok_self set: only the accounts listed by hand are used")
    else:
        raise RuntimeError("no accounts to follow: set tiktok_self in config/flow.local.json, or list accounts "
                           "in config/tracked_accounts.local.json (docs/setup.md)")


def step_poll(con, handles=None) -> None:
    import intake
    intake.settle_roles(con)
    intake.poll(con, handles)


def step_poll_new(con) -> None:
    import intake
    if handles := intake.unfetched(con):
        intake.poll(con, handles)


def step_stock(con, now: bool = False) -> int:
    import stock
    return stock.step(con, now)


def step_work(con, limit: int = 1000) -> int:
    """Download and sort listed posts. Downloads run a few ahead in worker threads while
    the engine works on the current post; new (probe) accounts go first so they are
    classified in the same run."""
    from concurrent.futures import ThreadPoolExecutor
    import engine_call
    import intake
    import posting
    import repost
    import sort
    repost.backfill(con)
    done, failures, start = 0, 0, time.monotonic()
    cfg = db.config()
    ignore = [cfg["tiktok_self"], *cfg["intake"].get("ignore_accounts", [])]
    import gc_flow
    # Bound growth even when posting is off and all retained assets are unused.
    cap = cfg["storage_cap_gb"] * gc_flow.GB
    used = gc_flow.usage()["total"]
    with ThreadPoolExecutor(max_workers=DOWNLOAD_THREADS) as pool:
        while done < limit and time.monotonic() - start < WORK_BUDGET_S:
            if used >= cap or shutil.disk_usage(db.DATA).free < FREE_DISK:
                db.log(con, "work", "storage limit reached, leaving downloads queued", "warn")
                break
            if failures >= STOP_AFTER_FAILURES:
                db.log(con, "work", f"{failures} posts in a row failed, leaving the rest queued", "warn")
                break
            # Posts of background accounts wait for their cover check (judge.prescreen) first.
            rows = [dict(r) for r in con.execute(
                "SELECT i.* FROM items i JOIN accounts a ON a.platform=i.platform AND a.handle=i.handle "
                "WHERE i.state='listed' AND a.active=1 AND i.handle NOT IN (SELECT value FROM json_each(?)) "
                "AND i.next_try_at<=? AND (a.role != 'background' OR i.cover IN ('ok','unavailable')) "
                # New ones first (0), then those whose turn to be tried again came first.
                "ORDER BY i.next_try_at, a.role='probe' DESC, i.posted_at DESC LIMIT ?",
                (json.dumps(ignore), time.time(), min(BATCH, limit - done))).fetchall()]
            if not rows:
                break
            jobs = [(item, pool.submit(intake.fetch, item)) for item in rows]
            for item, job in jobs:
                src, keep = None, False
                try:
                    src = intake.record(con, item, job.result())
                    item["caption"] = con.execute("SELECT caption FROM items WHERE item_id=?",
                                                  (item["item_id"],)).fetchone()[0]
                    sort.sort_item(con, item, src)
                    failures = 0
                except engine_call.EngineFault as e:
                    failures += 1
                    keep = True           # the machine's fault: the post may be gone when its turn comes again
                    intake.fail(con, item["item_id"], "captions" if isinstance(e, engine_call.CaptionFault) else "engine", str(e))
                except intake.TooLarge as e:
                    with db.tx(con):
                        con.execute("UPDATE items SET state='skipped', reason=?, updated_at=? WHERE item_id=?",
                                    (str(e), time.time(), item["item_id"]))
                        db.log(con, "work", f"{item['item_id']}: {e}", "warn")
                except Exception as e:  # noqa: BLE001 - one bad post must not stop the rest
                    if not posting.online():      # not the post's fault: no try is counted
                        db.log(con, "work", "no internet, leaving downloads queued", "warn")
                        return done
                    failures += 1
                    intake.fail(con, item["item_id"], "work", f"{type(e).__name__}: {e}")
                    traceback.print_exc()
                finally:
                    if src is not None and not keep:
                        Path(src).unlink(missing_ok=True)
                        Path(src).with_suffix(".complete.json").unlink(missing_ok=True)
                done += 1
            used = gc_flow.usage()["total"]
            intake.settle_roles(con)      # a new account's role is known before its next batch
    return done


def step_judge(con) -> dict:
    import intake
    import judge
    counts = judge.step(con)
    intake.settle_roles(con)
    if any(counts.values()):
        with db.tx(con):
            db.log(con, "judge", json.dumps(counts))
    return counts


def step_prescreen(con) -> dict:
    import judge
    counts = judge.prescreen(con)
    if counts:
        with db.tx(con):
            db.log(con, "prescreen", json.dumps(counts))
    return counts


def step_reciters(con) -> int:
    """Name reciters, then mark repeats and refresh library/index.csv (also after a removal)."""
    import records
    import repost
    n = _name_reciters(con)
    with db.tx(con):
        repeats = repost.tag_repeats(con)
    total = records.write_index(con)
    if n:
        db.log(con, "library", f"{total} recitations, {repeats} of them repeats of another post")
    return n


def _name_reciters(con) -> int:
    import reciter
    import voice
    n = 0
    by_voice = None
    by_repost = lambda a: reciter.from_reposts(con, a["item_id"], json.loads(a["verses"]))  # noqa: E731
    try:
        voice.fingerprint_missing(con)            # also tells copies of one recitation apart
        by_voice = voice.matcher(con) if db.config()["reciter"]["by_voice"] else None
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        # Names are optional: captions and comments still work without the voice model.
        db.log(con, "voice", f"{type(exc).__name__}: {exc}", "error")
    cfg = db.config()
    ignore = [cfg["tiktok_self"], *cfg["intake"].get("ignore_accounts", [])]
    # Those with a picture ready (their own) first, then newest: those are the ones composing
    # reaches first, so they get the day's comment lookups.
    for a in con.execute("SELECT a.*,i.url,i.caption,i.handle,s.reciter AS mapped_reciter FROM audio a "
                         "JOIN items i USING(item_id) JOIN accounts s USING(platform,handle) "
                         "WHERE a.reciter_checked=0 AND i.state='sorted' AND s.active=1 "
                         "AND i.handle NOT IN (SELECT value FROM json_each(?)) "
                         "ORDER BY (a.own_picture IS NOT NULL AND a.own_judged=1) DESC, a.created_at DESC",
                         (json.dumps(ignore),)).fetchall():
        # Parts of one post share its caption and comments: ask once.
        sib = con.execute("SELECT reciter, reciter_source FROM audio WHERE item_id=? AND reciter_checked=1 LIMIT 1",
                          (a["item_id"],)).fetchone()
        if sib:
            name, why = sib["reciter"], sib["reciter_source"]
        else:
            try:
                name, why = reciter.resolve(con, a, a, a["mapped_reciter"], by_voice=by_voice, by_repost=by_repost)
            except (ValueError, OSError, TypeError, KeyError, AttributeError) as exc:
                db.log(con, "reciter", f"{a['audio_id'][:12]} metadata unavailable: {type(exc).__name__}", "warn")
                continue
            if why == reciter.DEFERRED:
                continue            # caption gave no name; comments are asked for on a later day
        with db.tx(con):
            con.execute("UPDATE audio SET reciter=?, reciter_source=?, reciter_checked=1 WHERE audio_id=?",
                        (name, why, a["audio_id"]))
            db.log(con, "reciter", f"{a['audio_id'][:12]} ({a['handle']}): {name or 'none'} - {why}")
        n += 1
    # Those nothing named: reposts and known voices grow with the library, so look again (no
    # lookups) when something was sorted since the last look.
    latest = con.execute("SELECT MAX(updated_at) FROM items WHERE state='sorted'").fetchone()[0] or 0
    if latest <= _last(con, "names-again"):
        return n
    db.log(con, "names-again", "looking again for reciters nothing named")
    # The same knowledge can also show that a written name was wrong. It is then gone for good:
    # looking such a post up again could give the name back and take it away for ever.
    if by_voice:
        by_voice = voice.matcher(con)       # with the names given just now
    for a in con.execute("SELECT a.*, i.caption FROM audio a JOIN items i USING(item_id) WHERE a.reciter IS NOT NULL "
                         "AND a.reciter_source NOT LIKE '%voice match%' AND a.reciter_source<>'verified account mapping'").fetchall() if by_voice else []:
        if but := by_voice(a, a["reciter"], reciter.labelled(a["caption"], a["reciter"])):
            with db.tx(con):
                con.execute("UPDATE audio SET reciter=NULL, reciter_source=? WHERE audio_id=?",
                            (f"{a['reciter_source']} {a['reciter']}, but {but}", a["audio_id"]))
                db.log(con, "reciter", f"{a['audio_id'][:12]}: no longer {a['reciter']} - {but}")
    for a in con.execute("SELECT a.*, i.caption FROM audio a JOIN items i USING(item_id) WHERE a.reciter IS NULL "
                         "AND a.reciter_checked=1 AND a.reciter_source NOT LIKE '%, but the voice is %'").fetchall():
        name, why, settled = reciter.from_library(a, a["caption"], by_voice, by_repost)
        if name and settled:
            with db.tx(con):
                con.execute("UPDATE audio SET reciter=?, reciter_source=? WHERE audio_id=?",
                            (name, f"{a['reciter_source']}; {why}", a["audio_id"]))
                db.log(con, "reciter", f"{a['audio_id'][:12]}: {name} - {why}")
            n += 1
    return n


def step_compose(con, want: int | None = None) -> int:
    import compose
    import posting
    want = want if want is not None else posting.videos_wanted(con, db.config())
    made = 0
    rng = random.Random()
    for _ in range(want):
        if shutil.disk_usage(db.DATA).free < FREE_DISK / 5:          # a full disk is not the recitations' fault
            db.log(con, "compose", "less than 1 GB free on the disk; making no videos", "error")
            break
        try:
            r = compose.make_one(con, rng)
        except Exception as e:  # noqa: BLE001
            with db.tx(con):
                db.log(con, "compose", f"{type(e).__name__}: {e}", "error")
            break
        if not r:
            break
        made += 1
    return made


def models_missing() -> list[str]:
    wanted = json.loads((db.ROOT / "config" / "models.json").read_text(encoding="utf-8"))["models"]
    return [f"{m['folder']}/{name}" for m in wanted for name in m["files"]
            if not (db.ROOT / "models" / m["folder"] / name).exists()]


def tick(con) -> None:
    cfg = db.config()
    now = time.time()
    steps = []
    import browser
    import posting
    # An incomplete list (a warning) waits as long as a failed one: it is read signed in.
    if now - _last(con, "follow") > 24 * 3600 and now - _tried(con, "follow") > 6 * 3600 and not posting.paused(con):
        steps.append(("follow", step_follow))
    if now - _failed(con, "poll") < 2 * 3600:
        pass                              # TikTok refused or there was no internet: no hammering
    elif now - _last(con, "poll") > cfg["intake"]["poll_hours"] * 3600:
        steps.append(("poll", step_poll))
    else:
        steps.append(("poll", step_poll_new))
    steps += [("stock", step_stock), ("prescreen", step_prescreen), ("work", step_work), ("judge", step_judge),
              ("reciters", step_reciters), ("compose", step_compose),
              ("publish", posting.step_publish), ("gc", lambda c: __import__("gc_flow").collect(c))]
    import engine_call
    import intake
    # an unfollow that was cut off must not leave its videos to be posted
    steps[:0] = [("unfollow", intake.finish_unfollows)]
    steps.insert(len(steps) - 1, ("remind", posting.remind))          # after the flow has settled what it can by itself
    for name, fn in steps:
        try:
            if name == "work" and (gone := models_missing()):     # else every post would fail for good
                raise RuntimeError(f"nothing is sorted: {len(gone)} model files are missing, such as {gone[0]}. "
                                   "Run: python3 scripts/setup.py")
            fn(con)
        except Exception as e:  # noqa: BLE001 - log, keep going, retry next tick
            traceback.print_exc()
            try:
                db.log(con, name, f"{type(e).__name__}: {e}", "error")
            except sqlite3.Error:         # a full disk: the cleaning at the end still has to run
                traceback.print_exc()
            if isinstance(e, browser.Challenge):
                posting.pause(con, str(e))    # only the following list is read signed in
        if name == "work":
            engine_call.stop()        # frees the GPU for the picture judge


def status(con) -> dict:
    q = lambda s, *a: [dict(r) for r in con.execute(s, a)]  # noqa: E731
    import gc_flow
    import posting
    u = gc_flow.usage()
    return {
        "accounts": q("SELECT role, active, COUNT(*) n, GROUP_CONCAT(handle, ' ') handles FROM accounts "
                      "GROUP BY role, active"),
        "backgrounds": q("SELECT handle, json_extract(vibe,'$.vibe') vibe, CASE WHEN width>height THEN "
                         "'landscape' ELSE 'portrait' END shape, judged, COUNT(*) n, ROUND(SUM(duration)) seconds "
                         "FROM backgrounds GROUP BY 1,2,3,4 ORDER BY n DESC"),
        "recitation_looks": q("SELECT json_extract(vibe,'$.vibe') look, COUNT(*) n FROM audio GROUP BY 1"),
        "items": q("SELECT state, kind, COUNT(*) n FROM items GROUP BY state, kind"),
        "library": {"audio": q("SELECT COUNT(*) n, SUM(duration) seconds, SUM(reciter IS NOT NULL) named FROM audio")[0],
                    "backgrounds": q("SELECT COUNT(*) n, SUM(duration) seconds FROM backgrounds")[0]},
        "renders": q("SELECT state, COUNT(*) n FROM renders GROUP BY state"),
        "posts": q("SELECT platform, state, COUNT(*) n FROM posts GROUP BY platform, state"),
        "scheduled_until": q("SELECT platform, COUNT(*) n, datetime(MAX(slot_at),'unixepoch','localtime') until FROM posts "
                             "WHERE state='scheduled' GROUP BY platform"),
        "waiting_for_you": posting.trouble(con),
        "comments_left_this_month": __import__("reciter").comments_budget_left(con),
        "storage_gb": {k: round(v / 1024 ** 3, 3) for k, v in u.items()},
        "publishing": db.config()["publish"]["enabled"],
        "recent_problems": q("SELECT datetime(at,'unixepoch','localtime') at, step, message FROM events "
                             "WHERE level!='info' ORDER BY at DESC LIMIT 8"),
    }


def connect(con, service: str, file: str | None = None) -> None:
    """Save the key of a posting service. It is typed or approved by the user and never shown."""
    import getpass

    import posting
    import remote
    try:
        if service == "buffer":
            import buffer_api
            for c in buffer_api.connect(getpass.getpass("Paste the Buffer API key (it stays invisible; empty keeps the one you have), then Enter: ").strip()):
                print(f"connected: {c['service']} {c['name']}")
        else:
            import youtube_api
            files = sorted((f for d in ("Downloads", ".") for f in (Path.home() / d).glob("client_secret*.json")), key=lambda f: f.stat().st_mtime)
            got = youtube_api.connect(Path(file).expanduser() if file else files[-1] if files else None)
            print(f"connected: youtube {got['name']} ({got['id']})")
    except remote.NeedsUser as e:
        raise SystemExit(f"Not connected: {e}") from e
    posting.looked_at(con, service)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tick", "status", "follow", "poll", "stock", "prescreen", "work", "judge", "reciters",
                                    "compose", "publish", "gc", "login", "connect", "flag", "notice"])
    ap.add_argument("args", nargs="*")
    a = ap.parse_args()
    if a.cmd == "flag" and len(a.args) < 2:
        ap.error("flag needs the video's file name and what is wrong, e.g. flag 95a99478df4e-....mp4 \"repeat missing\"")
    if a.cmd == "connect" and (not a.args or a.args[0] not in ("buffer", "youtube")):
        ap.error("connect needs buffer or youtube")
    if a.args and a.cmd not in ("login", "connect", "poll", "work", "compose", "flag", "notice"):
        ap.error(f"{a.cmd} does not accept positional arguments")
    con = db.connect()
    if a.cmd == "login":
        import browser
        import posting
        browser.login()
        posting.looked_at(con, "following")
        print("TikTok: " + ("session cookie saved (site acceptance unverified)" if browser.signed_in()
                            else "no session saved. Check the login details or verification prompt"))
        return
    if a.cmd == "connect":
        connect(con, *a.args[:2])
        return
    import posting
    if a.cmd == "notice":                 # started by posting.remind
        import browser
        what = a.args[0]
        while posting.notice(con, what, " ".join(a.args[1:])):
            try:
                if what == "following":
                    browser.login(wait=1800)
                elif what in ("videos", "flow"):
                    subprocess.run(["xdg-open", str(db.DATA / "tick.log")], check=True)
                elif what == "buffer":
                    subprocess.run(["xdg-open", __import__("buffer_api").SETTINGS], check=True)
                else:
                    __import__("youtube_api").connect()
            except Exception:  # noqa: BLE001 - busy, or not finished: ask again while it is still needed
                traceback.print_exc()
                if what in posting.trouble(con):
                    time.sleep(5)
                    continue
                break
            posting.looked_at(con, what)
            break
        return
    posting.popups = True
    if a.cmd == "status":
        print(json.dumps(status(con), indent=1, ensure_ascii=False, default=str))
        return
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(LOCK, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        if a.cmd == "flag":
            raise SystemExit(f"another flow run is in progress: '{a.cmd}' was NOT done. Try again when it has ended")
        print("another flow run is in progress; nothing to do")
        return
    if a.cmd == "tick":
        tick(con)
    elif a.cmd == "follow":
        step_follow(con)
    elif a.cmd == "poll":
        step_poll(con, a.args or None)
    elif a.cmd == "stock":
        print(step_stock(con, now=True), "stock clips queued")
    elif a.cmd == "work":
        print(step_work(con, int(a.args[0]) if a.args else 1000), "items worked")
    elif a.cmd == "prescreen":
        print(json.dumps(step_prescreen(con)))
    elif a.cmd == "judge":
        print(json.dumps(step_judge(con)))
    elif a.cmd == "reciters":
        print(step_reciters(con), "audio checked")
    elif a.cmd == "compose":
        print(step_compose(con, int(a.args[0]) if a.args else None), "videos made")
    elif a.cmd == "publish":
        print(json.dumps(posting.step_publish(con), indent=1, default=str))
    elif a.cmd == "flag":
        import records
        print("moved to", records.flag(con, a.args[0], " ".join(a.args[1:])))
    elif a.cmd == "gc":
        import gc_flow
        print(json.dumps(gc_flow.collect(con)["usage"], indent=1))


if __name__ == "__main__":
    main()
