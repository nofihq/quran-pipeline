#!/usr/bin/env python3
"""The unattended flow: followed TikTok accounts -> library -> finished videos -> posts.

  .venv-flow/bin/python scripts/flow/run.py tick          # everything that is due (the timer runs this)
  .venv-flow/bin/python scripts/flow/run.py status
  .venv-flow/bin/python scripts/flow/run.py follow | poll [HANDLE..] | stock | work [N] | reciters | compose [N]
                                            | publish [--dry-run] | gc | login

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
import tempfile
import time
import traceback
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).parent))
import db  # noqa: E402

LOCK = db.DATA / "tick.lock"
DOWNLOAD_THREADS = 4    # posts fetched ahead while the engine works
BATCH = 8
WORK_BUDGET_S = 40 * 60        # one tick sorts downloads for at most this long


FREE_DISK = 5 * 1024 ** 3      # nothing is downloaded with less room than this on the disk
STOP_AFTER_FAILURES = 6        # posts in a row: the internet or the graphics card is the problem, not the posts
LIMIT_DAYS = 3                 # a daily upload limit that has not lifted for so long is something else
GIVE_UP_AFTER = 12             # failed tries since a platform's last post: its page changed, the user must look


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
    cfg = db.config()
    want = want if want is not None else videos_wanted(con, cfg)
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


def due_slots(cfg: dict, now: datetime, platform: str) -> list[datetime]:
    """Slots of the last two days at or before now, newest first."""
    tz = ZoneInfo(cfg["timezone"])
    out = []
    for back in (0, 1):
        day = (now.astimezone(tz) - timedelta(days=back)).date()
        for hhmm in cfg["publish"]["slots"].get(platform, []):
            h, m = map(int, hhmm.split(":"))
            t = datetime(day.year, day.month, day.day, h, m, tzinfo=tz)
            if t <= now:
                out.append(t)
    return sorted(out, reverse=True)


def coming_slots(cfg: dict, now: datetime, platform: str, days: int) -> list[datetime]:
    """Slots after now and within `days`, soonest first."""
    times = [datetime.combine((now + timedelta(days=d)).date(), datetime.strptime(t, "%H:%M").time(), ZoneInfo(cfg["timezone"]))
             for d in range(days + 1) for t in cfg["publish"]["slots"].get(platform, [])]
    return sorted(t for t in times if now < t <= now + timedelta(days=days))


def next_slot(cfg: dict, now: datetime, platform: str) -> datetime:
    times = [datetime.combine((now + timedelta(days=d)).date(), datetime.strptime(t, "%H:%M").time(), ZoneInfo(cfg["timezone"]))
             for d in (0, 1) for t in cfg["publish"]["slots"][platform]]
    return min(t for t in times if t > now)


def step_publish(con, dry_run: bool = False, only: list[str] | None = None) -> list[dict]:
    import posting
    cfg = db.config()
    pub = cfg["publish"]
    results = []
    if not pub["enabled"] and not dry_run:
        return results
    grace = timedelta(minutes=pub["missed_slot_grace_minutes"])
    for platform in only or pub["platforms"]:
        now = datetime.now(ZoneInfo(cfg["timezone"]))       # the one before may have taken long, or slept
        slots = due_slots(cfg, now, platform)
        if not slots:
            continue
        slot = slots[0]
        if not dry_run:
            _settle_unseen(con, platform)
        if not dry_run and platform not in running(con, cfg, strict=True):
            continue  # resolve a challenge or uncertain submission before another upload
        # A try that failed before the final click leaves the slot open for the next tick.
        # A claimed upload stays private and leaves it open too, for three uploads in all.
        used = [r[0] for r in con.execute("SELECT state FROM posts WHERE platform=? AND state<>'failed' AND (slot_at BETWEEN ? AND ? "
                                          "OR state='posted' AND posted_at BETWEEN ? AND ?)",      # not a time from a wrong clock
                                          (platform, *(slot.timestamp(), now.timestamp() + 3600) * 2))]
        claims = used.count("claimed")
        if (len(used) > claims or claims >= UPLOADS_PER_SLOT) and not dry_run:
            continue
        if now - slot > grace and next_slot(cfg, now, platform) - now < grace and not dry_run:
            continue                      # missed while asleep/off, and the next one is near: not two in a row
        if not posting.online(platform):
            db.log(con, "publish", f"{platform} cannot be reached; trying again next tick", "warn")
            continue
        row = _next_verified(con, platform, dry_run)
        if not row:
            with db.tx(con):
                db.log(con, "publish", f"{platform} slot {slot:%H:%M}: no finished video ready", "warn")
            continue
        results.append(_post(con, platform, dict(row), slot, dry_run))
        for _ in range(UPLOADS_PER_SLOT - 1 - claims):      # a claimed video stays private; try the next one
            row = None if dry_run or results[-1]["state"] != "claimed" or _far_ahead(con, cfg, platform) \
                else _next_verified(con, platform)
            if not row:
                break
            results.append(_post(con, platform, dict(row), slot, dry_run))
    if not dry_run:                       # what is due now comes first, on every platform
        for platform in only or pub["platforms"]:
            _check_due(con, platform)
            if made := _schedule_ahead(con, cfg, platform):
                results.append(made)
    return results


UPLOADS_PER_SLOT = 3


def _far_ahead(con, cfg, platform: str) -> bool:
    """Every claimed video replaced puts YouTube one ahead of the others. More than a buffer ahead,
    its slot stays empty instead: videos the others still need would be dropped as left over."""
    others = [p for p in running(con, cfg, strict=True) if p != platform]
    done = f"SELECT render_id FROM posts WHERE platform=? AND state IN {DONE_WITH}"
    return any(con.execute(f"SELECT COUNT(*) FROM renders WHERE state='ready' AND render_id IN ({done}) AND render_id NOT IN ({done})",
                           (platform, p)).fetchone()[0] > cfg["buffer_ready_posts"] for p in others)


UNSETTLED = "unsettled-"           # step of the event for each look that could not settle a cut-off post


def _resumed(con, platform: str) -> float:
    """When the user last said, or clicked, that this platform may go on."""
    return con.execute("SELECT MAX(at) FROM events WHERE step='publish' AND message LIKE ?", (f"{platform} resumed by the user%",)).fetchone()[0] or 0


def _settle_unseen(con, platform: str) -> None:
    """Posts whose end nobody saw. The tick lock is held, so one still 'pending' was cut off (no power,
    sleep, a crash). Without the final click nothing went up: it is tried again. After the click the
    account's own list tells, on every tick. A video still not in it after a day is left out on this
    platform and never tried again there, as it could go up twice; the third in a row waits until the user has looked."""
    import browser
    import posting
    with db.tx(con):
        con.execute("UPDATE posts SET state='failed', error='interrupted before the final click' "
                    "WHERE platform=? AND state='pending' AND listed_before IS NULL", (platform,))
        con.execute("UPDATE posts SET state='needs_user', error='interrupted after the final click' "
                    "WHERE platform=? AND state='pending'", (platform,))
    row = con.execute("SELECT p.*, r.caption FROM posts p JOIN renders r USING(render_id) WHERE p.platform=? "
                      "AND p.state='needs_user' AND p.listed_before IS NOT NULL", (platform,)).fetchone()
    if not row or posting.paused(con, platform) or not posting.online(platform):
        return
    ahead = (row["slot_at"] or 0) > row["clicked_at"]          # it was given to the site's own scheduler
    try:
        posting.sent = False                 # nothing is sent here: a page that cannot be read is no reason to stop
        with browser.session(wait=5) as ctx:
            page = ctx.new_page()
            # by its own words and day, not by a count: a scheduled one may have gone public meanwhile
            state = posting.found(page, platform, row["caption"], posting.clock(row["slot_at"] if ahead else row["clicked_at"]), row["remote_url"])
            posting.own_account(page, platform)
    except posting.Challenge as e:
        return posting.pause(con, platform, str(e))
    except TimeoutError:                                       # the flow's Chrome is in use: that was no look at all
        return
    except Exception as e:  # noqa: BLE001 - looked at again on the next tick
        return db.log(con, UNSETTLED + platform, f"the list cannot be read yet: {type(e).__name__}: {e}", "warn")
    now = time.time()
    last = [r[0] for r in con.execute("SELECT state FROM posts WHERE platform=? AND state<>'scheduled' AND posted_at IS NOT NULL ORDER BY posted_at DESC LIMIT 2", (platform,))]
    if not state:
        if now - row["clicked_at"] <= 86400:
            return
        if last == ["unsure"] * 2 and _resumed(con, platform) < row["clicked_at"]:
            return db.log(con, UNSETTLED + platform, "the third post in a row that is not on the account's list", "warn")
        state = "unsure"
    with db.tx(con):
        con.execute("UPDATE posts SET state=?, posted_at=? WHERE render_id=? AND platform=?", (state, None if state == "scheduled" else row["slot_at"] if ahead else row["clicked_at"], row["render_id"], platform))
        _settle(con, row["render_id"], now)
        db.log(con, "publish", f"{platform} {row['render_id']}: {state}, by the account's own list", "warn" if state == "unsure" else "info")


def _check_due(con, platform: str) -> None:
    """Scheduled videos whose time has come: are they public? One the site never made public is left out;
    when the last three are all missing, something is wrong with the account."""
    import browser
    import posting
    now = time.time()
    rows = con.execute("SELECT p.*, r.caption FROM posts p JOIN renders r USING(render_id) WHERE p.platform=? AND p.state='scheduled' "
                       "AND p.slot_at<? ORDER BY p.slot_at DESC", (platform, now - 900)).fetchall()
    if not rows or posting.paused(con, platform) or not posting.online(platform):
        return
    public, missing = [], []
    try:
        posting.sent = False                 # nothing is sent here: a page that cannot be read is no reason to stop
        with browser.session(wait=5) as ctx:
            page = ctx.new_page()
            for r in rows:
                try:
                    state = posting.found(page, platform, r["caption"], posting.clock(r["slot_at"]), r["remote_url"])
                except posting.NeedsUser:
                    raise
                except Exception as e:  # noqa: BLE001 - this one is looked at again on the next tick, the others count
                    db.log(con, "publish", f"{platform} {r['render_id']}: the list cannot be read yet: {type(e).__name__}: {e}", "warn")
                    continue
                if state == "posted":
                    public.append(r)
                elif now - r["slot_at"] > 6 * 3600:
                    missing.append(r)
            posting.own_account(page, platform)
    except posting.Challenge as e:
        return posting.pause(con, platform, str(e))
    except Exception as e:  # noqa: BLE001 - looked at again on the next tick
        return db.log(con, "publish", f"{platform}: the list cannot be read yet: {type(e).__name__}: {e}", "warn")
    with db.tx(con):
        for state, group in (("posted", public), ("unsure", missing)):
            for r in group:
                con.execute("UPDATE posts SET state=?, posted_at=slot_at WHERE render_id=? AND platform=?", (state, r["render_id"], platform))
                db.log(con, "publish", f"{platform} {r['render_id']}: " + ("posted by the site's schedule" if state == "posted" else
                       "was scheduled, but is not public"), "info" if state == "posted" else "warn")
    last = dict(con.execute("SELECT render_id, state FROM posts WHERE platform=? AND slot_at>clicked_at AND slot_at<? "      # one not known yet counts as neither
                            "AND state IN ('scheduled','needs_user','posted','unsure') ORDER BY slot_at DESC LIMIT 3", (platform, now)).fetchall())
    if list(last.values()) == ["unsure"] * 3 and any(r["render_id"] in last for r in missing):
        posting.pause(con, platform, "the last three scheduled videos did not go public")


SCHEDULE_LEAD = 90 * 60            # YouTube's checks alone can take 20 minutes; a nearer slot is posted at its time


def _resting(con, platform: str) -> bool:
    """Three tries in a row to schedule failed, the last one in the past six hours, or the site said in
    that time that it takes no more uploads today."""
    if time.time() - _tried(con, f"limit-{platform}") < 6 * 3600:
        return True
    since = con.execute("SELECT MAX(clicked_at) FROM posts WHERE platform=? AND slot_at>clicked_at AND state IN ('scheduled','posted')",
                        (platform,)).fetchone()[0] or 0
    fails = [r[0] for r in con.execute("SELECT at FROM events WHERE step=? AND at>?", (f"schedule-failed-{platform}", since))]
    return len(fails) >= 3 and time.time() - max(fails) < 6 * 3600


def _limited_for_days(con, platform: str) -> bool:
    """The site refused uploads today and on each of the days before, and took none: a day without a
    try says nothing."""
    tz = ZoneInfo(db.config()["timezone"])
    today = datetime.fromtimestamp(time.time(), tz).date()
    first = today - timedelta(days=LIMIT_DAYS - 1)
    since = max(datetime(first.year, first.month, first.day, tzinfo=tz).timestamp(), _resumed(con, platform))
    if con.execute("SELECT 1 FROM posts WHERE platform=? AND (clicked_at>? OR state='claimed' AND slot_at>?)", (platform, since, since)).fetchone():
        return False
    refused = con.execute("SELECT at FROM events WHERE step=? AND at>? AND at<=?", (f"limit-{platform}", since, time.time())).fetchall()
    return len({today} | {datetime.fromtimestamp(r[0], tz).date() for r in refused}) >= LIMIT_DAYS


def _schedule_ahead(con, cfg: dict, platform: str) -> dict | None:
    """Give one video to the site's own scheduler, for the first free slot of the coming days: it goes out
    even while the computer is off. One per run and a few a day, as a person would. When this keeps failing,
    the slots are simply posted at their time, and the scheduler is tried again every six hours."""
    import posting
    pub, now = cfg["publish"], datetime.now(ZoneInfo(cfg["timezone"]))
    if not pub["schedule_days"] or platform not in running(con, cfg, strict=True) \
            or _resting(con, platform):
        return None
    if con.execute("SELECT COUNT(*) FROM posts WHERE platform=? AND clicked_at>?", (platform, time.time() - 86400)).fetchone()[0] >= pub["schedule_per_day"]:
        return None
    taken = {round(r[0]) for r in con.execute("SELECT slot_at FROM posts WHERE platform=? AND state<>'failed' AND slot_at>? GROUP BY slot_at "
                                              "HAVING SUM(state<>'claimed') OR COUNT(*)>=?", (platform, now.timestamp(), UPLOADS_PER_SLOT))}
    slot = next((s for s in coming_slots(cfg, now, platform, pub["schedule_days"])
                 if s.timestamp() >= now.timestamp() + SCHEDULE_LEAD and round(s.timestamp()) not in taken
                 and s.minute % 5 == 0), None)            # TikTok knows only such times; others are posted at their time
    if not slot or not posting.online(platform) or not (row := _next_verified(con, platform)):
        return None
    return _post(con, platform, dict(row), slot, False, ahead=True)


DONE_WITH = "('draft','pending','scheduled','posted','needs_user','claimed','unsure')"     # a platform is done with, or stuck on, a video


def _next_verified(con, platform, dry_run: bool = False):
    """Skip missing, corrupt or unverified media before reserving a slot, and any copy of
    a recitation this platform reported as claimed. A rehearsal changes nothing."""
    import compose
    import media
    # Oldest first, one that failed too; after three failures it goes last for a day, so that a
    # video this platform will not take cannot block it, nor an outage lose it for good.
    rows = con.execute("SELECT * FROM renders r WHERE state='ready' AND render_id NOT IN "
                       f"(SELECT render_id FROM posts WHERE platform=? AND state IN {DONE_WITH}) "
                       "ORDER BY EXISTS (SELECT 1 FROM posts p WHERE p.render_id=r.render_id AND p.platform=? "
                       "AND p.state='failed' AND p.attempts>=3 AND p.slot_at>?), created_at",
                       (platform, platform, time.time() - 86400)).fetchall()
    claimed = db.config()["publish"].get(platform, {}).get("skip_claimed") and db.recitals(
        con, "r.render_id IN (SELECT render_id FROM posts WHERE platform=? AND state='claimed')", (platform,))
    # What went up here within the cooldown: that a finished video repeats it can come out later,
    # when a name or a voice is known.
    cool = time.time() - db.config()["library"]["audio_cooldown_days"] * 86400
    shown = db.recitals(con, "r.render_id IN (SELECT render_id FROM posts WHERE platform=? AND state IN ('posted','unsure','scheduled') AND COALESCE(posted_at,slot_at)>=?)",
                        (platform, cool))
    for row in rows:
        audio = con.execute("SELECT * FROM audio WHERE audio_id=?", (row["audio_id"],)).fetchone()
        if claimed and audio and any(compose.same_recitation(dict(audio), c) for c in claimed):
            continue
        if audio and any(compose.same_recitation(dict(audio), c) for c in shown):
            if not dry_run and not con.execute("SELECT 1 FROM posts WHERE render_id=? AND state<>'failed'", (row["render_id"],)).fetchone():
                with db.tx(con):
                    con.execute("UPDATE renders SET state='failed' WHERE render_id=?", (row["render_id"],))
                    db.log(con, "publish", f"{row['render_id']}: the same recitation was just posted; not used")
                Path(row["path"]).unlink(missing_ok=True)
            continue
        path = Path(row["path"])
        try:
            if row["sha256"] and path.stat().st_size == row["bytes"] and media.sha256(path) == row["sha256"]:
                return row
        except FileNotFoundError:
            pass
        if dry_run:
            continue
        with db.tx(con):
            con.execute("UPDATE renders SET state='failed' WHERE render_id=?", (row["render_id"],))
            db.log(con, "publish", f"{row['render_id']}: missing MP4 or unverified checksum", "error")
    return None


def _post(con, platform: str, render: dict, slot: datetime, dry_run: bool, ahead: bool = False) -> dict:
    """Post now, or with `ahead` hand the video to the site's own scheduler for `slot`."""
    import importlib

    import posting
    if platform not in ("tiktok", "instagram", "youtube"):
        raise NotImplementedError(f"{platform} posting is not built")
    publisher = importlib.import_module(f"post_{platform}")
    if not dry_run:
        with db.tx(con):
            con.execute("INSERT INTO posts(render_id,platform,state,slot_at,attempts) VALUES(?,?,'pending',?,1) "
                        "ON CONFLICT(render_id,platform) DO UPDATE SET state='pending',slot_at=excluded.slot_at,"
                        "attempts=attempts+1,error=NULL,listed_before=NULL,clicked_at=NULL,remote_url=NULL",
                        (render["render_id"], platform, slot.timestamp()))
    started, limited = time.time(), False

    def right_time() -> None:
        if not ahead and time.time() - started > 3600:           # the computer slept: that slot is long gone
            raise RuntimeError("the upload took over an hour; not sent")
        if not ahead and con.execute("SELECT 1 FROM posts WHERE platform=? AND render_id<>? AND state IN ('scheduled','posted') AND "
                                     "(slot_at BETWEEN ? AND ? OR posted_at BETWEEN ? AND ?)",
                                     (platform, render["render_id"], *(time.time() - 1800, time.time() + 1800) * 2)).fetchone():
            raise RuntimeError("another video goes out here within half an hour; not sent")

    def clicked(before: int, url: str | None) -> None:
        with db.tx(con):
            con.execute("UPDATE posts SET listed_before=?, clicked_at=?, remote_url=? WHERE render_id=? AND platform=?",
                        (before, time.time(), url, render["render_id"], platform))
    posting.sent, posting.on_click, posting.right_time = False, *((None, None) if dry_run else (clicked, right_time))
    try:
        with tempfile.TemporaryDirectory() as tmp, posting.awake():
            video = Path(render["path"])
            cover = posting.cover(video, Path(tmp) / "cover.jpg", render["duration"])
            res = publisher.post(video, render["caption"], dry_run=dry_run, cover=cover,
                                 **({"at": posting.clock(slot.timestamp())} if ahead else {}),
                                 **db.config()["publish"].get(platform, {}))
        state, error = res["state"], None
        if state not in ("claimed", "dry_run" if dry_run else "scheduled" if ahead else "posted"):
            posting.sent = True
            raise posting.NeedsUser("submission outcome unclear")
    except posting.Challenge as e:
        # Before the final click the video itself is untouched: only the platform waits.
        state, error, res = "needs_user" if posting.sent else "failed", str(e), {}
        if not dry_run:
            posting.pause(con, platform, str(e))
    except posting.NeedsUser as e:
        state, error, res = "needs_user", str(e), {}
    except posting.Limit as e:                 # nothing for the user to do, unless it has not lifted for days
        limited, state, error, res = True, "needs_user" if not ahead and _limited_for_days(con, platform) else "failed", str(e), {}
    except Exception as e:  # noqa: BLE001
        # Before the final click nothing was posted: try again. After it, only the user can tell.
        since = max(con.execute("SELECT MAX(posted_at) FROM posts WHERE platform=?", (platform,)).fetchone()[0] or 0, _resumed(con, platform))
        tries = con.execute("SELECT COUNT(*) FROM events WHERE step='publish-failed' AND at>? AND message LIKE ?",
                            (since, f"{platform} %")).fetchone()[0] + 1
        state, error, res = ("needs_user" if posting.sent or tries >= GIVE_UP_AFTER and not ahead else "failed"), f"{type(e).__name__}: {e}", {}
    finally:
        posting.on_click = posting.right_time = None
    if dry_run:
        with db.tx(con):
            db.log(con, "publish", f"dry run {platform} {render['render_id']}: {state} {error or ''}")
        return {"platform": platform, "render": render["render_id"], **res, "state": state, "error": error}
    now = time.time()
    with db.tx(con):
        con.execute("UPDATE posts SET state=?, posted_at=?, error=? WHERE render_id=? AND platform=?",
                    (state, now if state == "posted" else None, error, render["render_id"], platform))
        _settle(con, render["render_id"], now)
        db.log(con, f"limit-{platform}" if limited else (f"schedule-failed-{platform}" if ahead else "publish-failed") if state == "failed" else "publish",
               f"{platform} {render['render_id']}: {state} {f'for {slot:%d %b %H:%M}' if ahead else ''} {error or ''}",
               "info" if state in ("posted", "scheduled") else "warn")
    if state == "needs_user" and not posting.sent:       # after the click the next ticks look at the list themselves
        posting.tell(con, platform, error)
    return {"platform": platform, "render": render["render_id"], "state": state, "error": error}


def _settle(con, render_id: str, now: float) -> None:
    """A video every platform has (one on a site's own schedule too), or refused as claimed, is finished."""
    if all(con.execute("SELECT 1 FROM posts WHERE render_id=? AND platform=? AND state IN ('scheduled','posted','claimed','unsure')",
                       (render_id, p)).fetchone() for p in db.config()["publish"]["platforms"]):
        con.execute("UPDATE renders SET state='posted', done_at=? WHERE render_id=?", (now, render_id))


def running(con, cfg, strict: bool = False) -> list[str]:
    """The platforms not waiting for the user; all of them when every one is, unless `strict`."""
    every = cfg["publish"]["platforms"]
    waiting = {r[0] for r in con.execute("SELECT platform FROM posts WHERE state IN ('pending','needs_user') "
                                         "UNION SELECT platform FROM paused")}
    left = [p for p in every if p not in waiting]
    return left if strict else left or every


def resume(con, platform: str, outcome: str | None) -> str:
    """The user has settled what a platform asked for. `outcome` says what became of an upload
    whose end nobody saw: 'posted', or 'retry' when it is not on the platform."""
    stuck = con.execute("SELECT render_id, error FROM posts WHERE platform=? AND state IN ('pending','needs_user')", (platform,)).fetchall()
    if stuck and outcome not in ("posted", "retry"):
        return (f"{platform} may or may not have taken {', '.join(r['render_id'] for r in stuck)}. Look on {platform}, then run "
                f"'resume {platform} posted' or 'resume {platform} retry'.")
    now = time.time()
    with db.tx(con):
        con.execute("DELETE FROM paused WHERE platform=?", (platform,))
        for r in stuck:
            con.execute("UPDATE posts SET state=?, posted_at=? WHERE render_id=? AND platform=?",
                        ("posted" if outcome == "posted" else "failed", now if outcome == "posted" else None, r["render_id"], platform))
            _settle(con, r["render_id"], now)
        db.log(con, "publish", f"{platform} resumed by the user {outcome or ''}")
    return f"{platform} goes on"


def needs_user(con) -> dict[str, str]:
    """The platforms only the user can get going again, and why. A post cut off after its last click is
    settled by the flow itself: it counts only after two days, and three looks that did not help."""
    waiting = dict(con.execute("SELECT platform, error FROM posts WHERE state='needs_user' AND clicked_at IS NULL").fetchall())
    for platform, error, clicked in con.execute("SELECT platform, error, clicked_at FROM posts WHERE state='needs_user' AND clicked_at<?",
                                                (time.time() - 2 * 86400,)).fetchall():
        looks = con.execute("SELECT COUNT(*) FROM events WHERE step=? AND at>?", (UNSETTLED + platform, max(clicked, _resumed(con, platform)))).fetchone()[0]
        if looks >= 3:
            waiting[platform] = error
    return {**waiting, **dict(con.execute("SELECT platform, reason FROM paused").fetchall())}


def remind(con) -> None:
    """Say once a day which platforms still wait for the user: the first notice may have been missed."""
    import posting
    if not db.config()["publish"]["enabled"]:
        return
    for platform, reason in needs_user(con).items():
        told = con.execute("SELECT MAX(at) FROM events WHERE step='remind' AND message=? AND at<=?", (platform, time.time() + 60)).fetchone()[0] or 0
        if time.time() - told > 24 * 3600:
            posting.tell(con, platform, reason or "")


def reopened(con, platform: str) -> str:
    """The user clicked the notification, looked at the site and closed the window: go on. What was never
    sent is tried again. A post that may be up is looked for again (_settle_unseen), which then decides."""
    with db.tx(con):
        con.execute("DELETE FROM paused WHERE platform=?", (platform,))
        con.execute("UPDATE posts SET state='failed' WHERE platform=? AND state='needs_user' AND clicked_at IS NULL", (platform,))
        db.log(con, "publish", f"{platform} resumed by the user")
    return f"{platform} goes on"


def videos_wanted(con, cfg) -> int:
    """How many to make so that every platform has a full buffer. One platform waiting for the
    user must not starve the others, nor pile up videos without end."""
    ready = con.execute("SELECT COUNT(*) FROM renders WHERE state='ready'").fetchone()[0]
    buffer = cfg["buffer_ready_posts"]
    platforms = running(con, cfg)
    left = min((con.execute("SELECT COUNT(*) FROM renders WHERE state='ready' AND render_id NOT IN "
                            f"(SELECT render_id FROM posts WHERE platform=? AND state IN {DONE_WITH})", (p,)).fetchone()[0]
                for p in platforms), default=ready)
    return max(0, min(buffer - left, 4 * buffer - ready))


def models_missing() -> list[str]:
    wanted = json.loads((db.ROOT / "config" / "models.json").read_text(encoding="utf-8"))["models"]
    return [f"{m['folder']}/{name}" for m in wanted for name in m["files"]
            if not (db.ROOT / "models" / m["folder"] / name).exists()]


def tick(con) -> None:
    cfg = db.config()
    now = time.time()
    steps = []
    import posting
    # An incomplete list (a warning) waits as long as a failed one: it is read signed in.
    if now - _last(con, "follow") > 24 * 3600 and now - _tried(con, "follow") > 6 * 3600 and not posting.paused(con, "tiktok"):
        steps.append(("follow", step_follow))
    if now - _failed(con, "poll") < 2 * 3600:
        pass                              # TikTok refused or there was no internet: no hammering
    elif now - _last(con, "poll") > cfg["intake"]["poll_hours"] * 3600:
        steps.append(("poll", step_poll))
    else:
        steps.append(("poll", step_poll_new))
    steps += [("stock", step_stock), ("prescreen", step_prescreen), ("work", step_work), ("judge", step_judge),
              ("reciters", step_reciters), ("compose", step_compose),
              ("publish", step_publish), ("gc", lambda c: __import__("gc_flow").collect(c))]
    import engine_call
    import intake
    # an unfollow that was cut off must not leave its videos to be posted
    steps[:0] = [("unfollow", intake.finish_unfollows)]
    steps.insert(len(steps) - 1, ("remind", remind))          # after the flow has settled what it can by itself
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
            if isinstance(e, posting.Challenge):
                posting.pause(con, "tiktok", str(e))          # only the following list is read signed in here
        if name == "work":
            engine_call.stop()        # frees the GPU for the picture judge


def status(con) -> dict:
    q = lambda s, *a: [dict(r) for r in con.execute(s, a)]  # noqa: E731
    import gc_flow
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
        "waiting_for_you": q("SELECT platform, reason, datetime(at,'unixepoch','localtime') since FROM paused UNION ALL "
                             "SELECT platform, error, datetime(slot_at,'unixepoch','localtime') FROM posts WHERE state IN ('pending','needs_user')"),
        "comments_left_this_month": __import__("reciter").comments_budget_left(con),
        "storage_gb": {k: round(v / 1024 ** 3, 3) for k, v in u.items()},
        "publishing": db.config()["publish"]["enabled"],
        "recent_problems": q("SELECT datetime(at,'unixepoch','localtime') at, step, message FROM events "
                             "WHERE level!='info' ORDER BY at DESC LIMIT 8"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tick", "status", "follow", "poll", "stock", "prescreen", "work", "judge", "reciters",
                                    "compose", "publish", "gc", "login", "flag", "resume", "notice"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--dry-run", action="store_true", help="publish only: everything but the last click (YouTube keeps a private draft)")
    a = ap.parse_intermixed_args()
    if a.dry_run and a.cmd != "publish":
        ap.error("--dry-run only applies to publish")
    if a.cmd == "flag" and len(a.args) < 2:
        ap.error("flag needs the video's file name and what is wrong, e.g. flag 95a99478df4e-....mp4 \"repeat missing\"")
    if a.cmd == "resume" and (not a.args or a.args[0] not in ("tiktok", "instagram", "youtube")):
        ap.error("resume needs the platform: tiktok, instagram or youtube")
    if a.args and a.cmd not in ("login", "poll", "work", "compose", "publish", "flag", "resume", "notice"):
        ap.error(f"{a.cmd} does not accept positional arguments")
    if a.cmd == "login":
        import browser
        if len(a.args) > 1 or (a.args and a.args[0] not in browser.LOGIN_URLS):
            ap.error("login accepts one optional platform: instagram, youtube or tiktok")
        platform = a.args[0] if a.args else None
        browser.login(platform)
        if platform:
            saved = browser.signed_in(platform)[platform]
            print(f"{platform}: " + ("session cookie saved (site acceptance unverified)" if saved
                                     else "no session saved. Check the login details or verification prompt"))
        return
    con = db.connect()
    import posting
    if a.cmd == "notice":                 # started by posting.tell
        import browser
        while posting.notice(a.args[0], " ".join(a.args[1:])):
            try:
                browser.login(a.args[0], wait=1800)
            except TimeoutError:                           # the flow's Chrome was busy all along: ask again, if still needed
                if a.args[0] in needs_user(con):
                    continue
                break
            print(reopened(con, a.args[0]))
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
        if a.cmd in ("flag", "resume"):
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
        if set(a.args) - set(db.config()["publish"]["platforms"]):
            ap.error("publish accepts only the platforms in config/flow.json")
        print(json.dumps(step_publish(con, a.dry_run, a.args), indent=1, default=str))
    elif a.cmd == "resume":
        print(resume(con, a.args[0], a.args[1] if len(a.args) > 1 else None))
    elif a.cmd == "flag":
        import records
        print("moved to", records.flag(con, a.args[0], " ".join(a.args[1:])))
    elif a.cmd == "gc":
        import gc_flow
        print(json.dumps(gc_flow.collect(con)["usage"], indent=1))


if __name__ == "__main__":
    main()
