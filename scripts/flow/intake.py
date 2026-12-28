"""Intake: which accounts to follow, what they posted, and the downloads.

- The account list comes from the TikTok accounts the user follows (read in the
  flow's signed-in Chrome), plus any listed in config/tracked_accounts.local.json.
- Post lists and downloads use yt-dlp on public pages (no login needed). The
  newest `probe_posts` posts show what an account is now; then its last
  `backfill_scan` posts are listed and the most viewed are taken
  (`backfill_per_account`, `background_backfill`); later polls take what is new.
- Downloads take TikTok's playback file, never the "download" format that yt-dlp
  marks as watermarked.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import time
import urllib.parse
from pathlib import Path

import db

ROOT = db.ROOT
YTDLP = [str(ROOT / ".venv-flow" / "bin" / "yt-dlp"), "--ignore-config", "--no-warnings", "--no-cache-dir",
         "--socket-timeout", "20", "--retries", "2"]
DOWNLOADS = db.DATA / "downloads"
RETRY_WAITS = (1800, 7200, 6 * 3600)          # s before the next try of a failed item


def sync_following(con) -> dict:
    """Read the user's TikTok following list in the flow browser and store it.

    The profile's Following popup shows only the newest 30 and never loads more, so the
    list is read from the left panel instead: "See more" opens "Following accounts",
    which loads 25 more each time it is scrolled to its end (TikTok's scene-21 list)."""
    import browser
    me = db.config()["tiktok_self"]
    found: dict[str, str] = {}           # handle -> TikTok id
    hidden = set()

    def on(resp):
        if "/api/user/list" not in resp.url:
            return
        q = dict(urllib.parse.parse_qsl(urllib.parse.urlparse(resp.url).query))
        if q.get("scene") != "21":                 # 21: the signed-in user's following
            return
        try:
            for it in resp.json().get("userList") or []:
                if it["user"].get("uniqueId"):       # a removed or hidden account has none
                    found[it["user"]["uniqueId"]] = str(it["user"].get("id") or "")
                elif it["user"].get("id"):
                    hidden.add(str(it["user"]["id"]))
        except Exception:  # noqa: BLE001 - one bad page is retried
            pass

    with browser.session(wait=30) as ctx:
        page = ctx.new_page()
        page.on("response", on)
        page.goto(f"https://www.tiktok.com/@{me}", wait_until="domcontentloaded", timeout=90000)
        page.wait_for_timeout(3000)
        browser.guard(page, me)          # the panel lists whom the signed-in account follows
        count_text = page.locator('[data-e2e="following-count"]').first.inner_text(timeout=30000)
        expected = _count(count_text)
        page.wait_for_timeout(4000)
        more = page.get_by_text(re.compile(r"^(See more|See all|View all|Show more)$", re.I))
        if more.count():
            more.first.click(timeout=10000)   # opens the "Following accounts" panel, 25 a page
            page.wait_for_timeout(3000)
        stale = 0
        while stale < 4 and len(found) + len(hidden) < expected:
            n = len(found)
            # scroll the panel (and any list on the left) to its end so the next page loads
            page.evaluate("""() => [...document.querySelectorAll('div,ul')].filter(e => e.scrollHeight > e.clientHeight + 20
                && /auto|scroll/.test(getComputedStyle(e).overflowY) && e.getBoundingClientRect().left < 400)
                .forEach(e => { e.scrollTop = e.scrollHeight; })""")
            page.mouse.move(230, 600)
            page.mouse.wheel(0, 2000)
            page.wait_for_timeout(1500)
            stale = stale + 1 if len(found) == n else 0
        if len(found) + len(hidden) != expected:
            browser.shot(page, "following-short")
    return apply_following(con, sorted(found), expected, hidden=hidden, ids=found)


UNFOLLOW_CONFIRM_S = 20 * 3600        # an account must be missing from two daily lists


def _rename(con, old: str, new: str) -> None:
    """The same account under a new handle keeps its role, posts and library."""
    con.execute("UPDATE accounts SET handle=? WHERE platform='tiktok' AND handle=?", (new, old))
    con.execute("UPDATE items SET handle=? WHERE platform='tiktok' AND handle=?", (new, old))
    con.execute("UPDATE backgrounds SET handle=? WHERE handle=?", (new, old))
    db.log(con, "follow", f"@{old} is now @{new}")


def _former_handles(con, handle: str, posts: list[dict]) -> list[str]:
    """Handles under which posts of this account are stored: a video has one author, so the
    account was renamed (seen before TikTok gave us its id)."""
    return [r[0] for r in con.execute(
        "SELECT DISTINCT handle FROM items WHERE platform='tiktok' AND handle<>? AND item_id IN (SELECT 'tiktok:'||value FROM json_each(?))",
        (handle, json.dumps([p["id"] for p in posts])))]


def _adopt(con, old: str, new: str):
    """`new` is `old` renamed, though both have a row: the older one, with its role, posts and
    library, goes on under the new name. Returns the account's row."""
    with db.tx(con):
        fresh = con.execute("SELECT uid, source FROM accounts WHERE platform='tiktok' AND handle=?", (new,)).fetchone()
        was = con.execute("SELECT active FROM accounts WHERE platform='tiktok' AND handle=?", (old,)).fetchone()
        if was:
            con.execute("DELETE FROM accounts WHERE platform='tiktok' AND handle=?", (new,))
        _rename(con, old, new)
        con.execute("UPDATE accounts SET active=1, missing_at=NULL, uid=COALESCE(NULLIF(?,''),uid), source=? WHERE platform='tiktok' AND handle=?",
                    (fresh["uid"] or "", fresh["source"], new))
        if was and not was["active"]:
            con.execute("UPDATE accounts SET backfilled=0, polled_at=NULL WHERE platform='tiktok' AND handle=?", (new,))
            con.execute("UPDATE items SET state='listed', next_try_at=0 WHERE handle=? AND state='dropped'", (new,))
    return con.execute("SELECT * FROM accounts WHERE platform='tiktok' AND handle=?", (new,)).fetchone()


def apply_following(con, handles: list[str], expected: int, *, hidden=(), ids: dict[str, str] | None = None) -> dict:
    """Store the following list read from TikTok. A new account is added (classified on its
    next poll); a re-followed one comes back with its posts. An account missing from two
    complete lists a day apart is no longer followed and is dropped: not polled, its pending
    posts skipped and its unposted library pieces removed. `hidden`: ids TikTok listed
    without a handle; `ids`: handle -> id, by which a renamed or hidden account is known."""
    now = time.time()
    handles, ids, hidden = sorted(set(handles)), ids or {}, set(hidden)
    if not handles or len(handles) + len(hidden) > expected:
        raise ValueError("empty or inconsistent following list, keeping existing accounts")
    complete = len(handles) + len(hidden) == expected
    added, back, dropped = [], [], []
    with db.tx(con):
        known = {r["uid"]: r["handle"] for r in con.execute("SELECT uid, handle FROM accounts WHERE platform='tiktok' "
                                                            "AND uid IS NOT NULL")}
        for r in con.execute("SELECT handle, uid FROM accounts WHERE platform='tiktok' AND COALESCE(uid,'')<>''").fetchall():
            if ids.get(r["handle"], r["uid"]) not in ("", r["uid"]):       # someone else took this handle
                _rename(con, r["handle"], f"{r['handle']}~{r['uid']}")
                known[r["uid"]] = f"{r['handle']}~{r['uid']}"
        for uid in hidden & set(known):                                    # still followed, only without a name today
            con.execute("UPDATE accounts SET missing_at=NULL WHERE platform='tiktok' AND uid=?", (uid,))
        for h in handles:
            old = known.get(ids.get(h))
            if old and old != h and old not in handles and not con.execute(
                    "SELECT 1 FROM accounts WHERE platform='tiktok' AND handle=?", (h,)).fetchone():
                _rename(con, old, h)
            row = con.execute("SELECT active FROM accounts WHERE platform='tiktok' AND handle=?", (h,)).fetchone()
            if row is None:
                con.execute("INSERT INTO accounts(platform,handle,source,added_at) VALUES('tiktok',?,'following',?)",
                            (h, now))
                added.append(h)
            elif not row["active"]:
                con.execute("UPDATE accounts SET active=1, backfilled=0, polled_at=NULL WHERE platform='tiktok' "
                            "AND handle=?", (h,))
                con.execute("UPDATE items SET state='listed', next_try_at=0 WHERE handle=? AND state='dropped'", (h,))
                back.append(h)
            con.execute("UPDATE accounts SET missing_at=NULL, uid=COALESCE(NULLIF(?,''),uid) WHERE platform='tiktok' "
                        "AND handle=?", (ids.get(h, ""), h))
        if complete:  # a hidden account must actually have been observed
            unknown = hidden - set(known)       # listed without a handle, and not one of ours by id
            for h, uid, missing in con.execute("SELECT handle, uid, missing_at FROM accounts WHERE platform='tiktok' "
                                               "AND source='following' AND active=1").fetchall():
                if h in handles or uid in hidden or not uid and unknown:
                    continue
                if missing is None:
                    con.execute("UPDATE accounts SET missing_at=? WHERE platform='tiktok' AND handle=?", (now, h))
                elif now - missing >= UNFOLLOW_CONFIRM_S:
                    con.execute("UPDATE accounts SET active=0 WHERE platform='tiktok' AND handle=?", (h,))
                    dropped.append(h)
        db.log(con, "follow", f"{len(handles)} of {expected} followed accounts read; new {added}, back {back}, "
               f"unfollowed {dropped}", "info" if complete else "warn")
    finish_unfollows(con)
    return {"expected": expected, "found": len(handles), "added": added, "back": back, "dropped": dropped}


def finish_unfollows(con) -> None:
    """Clear what unfollowed accounts left, also when an earlier run was cut off doing it."""
    for (h,) in con.execute("SELECT handle FROM accounts WHERE platform='tiktok' AND active=0 "
                            "AND source='following'").fetchall():
        drop_account(con, h)


def drop_account(con, handle: str) -> dict:
    """An unfollowed account: its pending posts wait as 'dropped' (they come back if it is
    followed again) and every library piece of it not yet posted is removed."""
    import shutil
    with db.tx(con):
        pending = con.execute("UPDATE items SET state='dropped' WHERE handle=? AND state='listed'", (handle,)).rowcount
    # A video some platform already has leaves as expired: its row is what stops a copy of it
    # from being posted there again.
    with db.tx(con):
        for r in con.execute("SELECT r.render_id, r.path FROM renders r WHERE r.state='ready' AND (r.audio_id IN "
                             "(SELECT audio_id FROM audio JOIN items USING(item_id) WHERE handle=?) OR EXISTS (SELECT 1 FROM "
                             "json_each(r.backgrounds) j JOIN backgrounds b ON b.bg_id=j.value WHERE b.handle=?)) AND EXISTS "
                             "(SELECT 1 FROM posts p WHERE p.render_id=r.render_id AND p.state IN "
                             "('scheduled','posted','pending','needs_user','claimed','unsure'))", (handle, handle)).fetchall():
            con.execute("UPDATE renders SET state='expired', bytes=0, done_at=? WHERE render_id=?", (time.time(), r["render_id"]))
            Path(r["path"]).unlink(missing_ok=True)
    retained = {r[0] for r in con.execute("SELECT audio_id FROM renders WHERE state IN ('posted','expired','draft')")}
    gone = {"pending posts": pending, "audio": 0, "backgrounds": 0, "videos": 0}
    for a in con.execute("SELECT a.* FROM audio a JOIN items i USING(item_id) WHERE i.handle=?", (handle,)).fetchall():
        for r in con.execute("SELECT render_id, path FROM renders WHERE audio_id=? AND state='ready'",
                             (a["audio_id"],)).fetchall():
            Path(r["path"]).unlink(missing_ok=True)
            with db.tx(con):
                con.execute("DELETE FROM renders WHERE render_id=?", (r["render_id"],))
            gone["videos"] += 1
        if a["audio_id"] in retained:
            continue
        Path(a["path"]).unlink(missing_ok=True)
        if a["own_picture"]:
            Path(a["own_picture"]).unlink(missing_ok=True)
        if a["job_dir"]:
            shutil.rmtree(a["job_dir"], ignore_errors=True)
        with db.tx(con):
            db.forget_audio(con, a["audio_id"])
            # Copies of it that accounts still followed posted take its place.
            con.execute("DELETE FROM heard WHERE item_id=?", (a["item_id"],))
            con.execute("UPDATE items SET state='listed', next_try_at=0 WHERE reason=? AND handle IN "
                        "(SELECT handle FROM accounts WHERE active=1)", (f"same recording as {a['item_id']}",))
            con.execute("UPDATE items SET state='dropped' WHERE item_id=?", (a["item_id"],))
        gone["audio"] += 1
    for b in con.execute("SELECT * FROM backgrounds WHERE handle=?", (handle,)).fetchall():
        for r in con.execute("SELECT render_id, path FROM renders WHERE state='ready' AND backgrounds LIKE ?",
                             (f'%"{b["bg_id"]}"%',)).fetchall():
            Path(r["path"]).unlink(missing_ok=True)
            with db.tx(con):
                con.execute("DELETE FROM renders WHERE render_id=?", (r["render_id"],))
            gone["videos"] += 1
        if con.execute("SELECT 1 FROM renders r, json_each(r.backgrounds) j WHERE r.state='draft' AND j.value=?",
                       (b["bg_id"],)).fetchone():
            continue
        Path(b["path"]).unlink(missing_ok=True)
        with db.tx(con):
            con.execute("DELETE FROM backgrounds WHERE bg_id=?", (b["bg_id"],))
            con.execute("UPDATE items SET state='dropped' WHERE item_id=?", (b["item_id"],))
        gone["backgrounds"] += 1
    if any(gone.values()):
        with db.tx(con):
            db.log(con, "unfollow", f"@{handle} unfollowed: removed {gone}")
    return gone


def _count(text: str) -> int:
    t = text.strip().upper().replace(",", "")
    mult = 1000 if t.endswith("K") else 1_000_000 if t.endswith("M") else 1
    return int(float(t.rstrip("KM")) * mult)


def load_config_accounts(con) -> None:
    """Accounts listed by hand, and verified one-reciter mappings. The person's own list
    (not in git) stands in for the shipped one, which is empty."""
    path = next((p for p in (ROOT / "config" / "tracked_accounts.local.json",
                             ROOT / "config" / "tracked_accounts.json") if p.exists()), None)
    if path is None:
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    now = time.time()
    with db.tx(con):
        for row in data.get("tiktok", []):
            if not row.get("flow"):
                continue                      # the old seed list is not the user's choice
            con.execute("INSERT INTO accounts(platform,handle,source,added_at) VALUES('tiktok',?,'config',?) "
                        "ON CONFLICT(platform,handle) DO NOTHING", (row["account"], now))
        for row in data.get("tiktok", []):
            if row.get("reciter_mapping") == "verified" and row.get("reciter"):
                con.execute("UPDATE accounts SET reciter=? WHERE platform='tiktok' AND handle=?",
                            (row["reciter"], row["account"]))


def list_posts(handle: str, limit: int) -> list[dict]:
    """Newest first: id, timestamp, duration and caption of an account's public posts."""
    out = subprocess.run([*YTDLP, "--flat-playlist", "--playlist-end", str(limit), "--print",
                          "%(.{id,timestamp,duration,title,description,url,view_count,uploader_id})j",
                          f"https://www.tiktok.com/@{handle}"],
                         capture_output=True, text=True, timeout=300)
    posts = []
    for line in out.stdout.splitlines():
        try:
            posts.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"incomplete post listing for @{handle}") from exc
    if out.returncode:
        raise RuntimeError(f"yt-dlp could not list @{handle}: {out.stderr.strip()[-300:]}")
    return posts


def _limit(row, cfg) -> int:
    if row["role"] in (None, "probe", "other"):
        return cfg["probe_posts"]             # a few recent posts decide what the account is
    if row["backfilled"]:
        return cfg["new_per_poll"]            # only what is new: a creator who stopped posting costs one listing
    return cfg["backfill_scan"]


def most_viewed(posts: list[dict], row, cfg) -> set[str]:
    """Ids a first full listing takes: the most viewed posts of a usable length."""
    fits = [p for p in posts if p.get("duration") is None or cfg["min_seconds"] <= p["duration"] <= cfg["max_seconds"]]
    count = cfg["background_backfill"] if row["role"] == "background" else cfg["backfill_per_account"]
    return {p["id"] for p in sorted(fits, key=lambda p: -(p.get("view_count") or 0))[:count]}


def unfetched(con) -> list[str]:
    """New follows not yet probed, and accounts just recognised whose most viewed posts are
    still to come: these do not wait for the next full poll."""
    return [r[0] for r in con.execute(
        "SELECT handle FROM accounts WHERE platform='tiktok' AND active=1 AND "
        "((COALESCE(role,'probe')='probe' AND polled_at IS NULL) OR (role IN ('recitation','background') AND backfilled=0))")]


def _incomplete(con, row, posts: list[dict], known: int, limit: int, cfg) -> bool:
    """A listing that would lose posts if taken as the whole truth: nothing at all from an
    account that posts, or a short page that does not reach the posts already known."""
    if row["role"] not in ("recitation", "background"):
        return False
    if not posts:
        return True
    have = con.execute("SELECT COUNT(*) FROM items WHERE platform='tiktok' AND handle=?", (row["handle"],)).fetchone()[0]
    if not row["backfilled"]:          # the first long listing brought nothing but what the first look had shown
        if known < len(posts) or len(posts) >= limit:
            return False
    elif known >= min(4, have) or len(posts) >= limit:
        return False
    # Pinned posts are old and always listed: a few known posts do not mean the page is whole.
    # After three days of asking, believe it: the old posts may be deleted.
    # An account that is only just new may have no more than that: it is asked at every run, so for hours only.
    return time.time() - (row["short_at"] or time.time()) < (3 * 86400 if row["backfilled"] else 6 * 3600)


def poll(con, handles: list[str] | None = None) -> dict:
    """List new posts of every followed account. Listings run in parallel (each is one
    yt-dlp page request); the database is written from this thread only."""
    from concurrent.futures import ThreadPoolExecutor
    cfg = db.config()["intake"]
    ignore = set(cfg.get("ignore_accounts") or []) | {db.config()["tiktok_self"]}
    # The one read longest ago comes first: when TikTok stops answering halfway, the next try goes on with the rest.
    rows = [r for r in con.execute("SELECT handle, backfilled, role, polled_at, short_at, uid FROM accounts "
                                   "WHERE platform='tiktok' AND active=1 ORDER BY polled_at").fetchall()
            if not (handles and r["handle"] not in handles) and r["handle"] not in ignore
            and not (r["role"] == "other" and time.time() - (r["polled_at"] or 0) < cfg["reprobe_days"] * 86400)]

    def known(posts) -> int:
        return sum(1 for p in posts if con.execute("SELECT 1 FROM items WHERE item_id=?",
                                                   (f"tiktok:{p['id']}",)).fetchone())

    def fetch(row):
        try:
            return list_posts(row["handle"], _limit(row, cfg)), None
        except (RuntimeError, subprocess.TimeoutExpired) as e:
            return None, str(e)

    with ThreadPoolExecutor(max_workers=cfg.get("poll_threads", 6)) as ex:
        listed = list(ex.map(fetch, rows))
    added, errors = 0, []
    for row, (posts, err) in zip(rows, listed):
        handle = row["handle"]
        others = lambda listed: bool(row["uid"]) and any(p.get("uploader_id") not in (None, "", row["uid"]) for p in listed or [])
        if others(posts):
            # the account was renamed and someone else took its handle: the next following list tells
            posts, err = None, f"@{handle} belongs to someone else now; its posts are not taken"
        for old in _former_handles(con, handle, posts or []):
            row = _adopt(con, old, handle)
        limit = _limit(row, cfg)
        try:
            # Pinned posts come first and are old, so a known post does not mean the rest is
            # known. After a long gap (PC off), widen the window until it reaches known posts.
            while posts is not None and row["backfilled"] and row["role"] in ("recitation", "background") \
                    and known(posts) < 4 and len(posts) >= limit and limit < cfg["backfill_per_account"]:
                limit = min(limit * 2, cfg["backfill_per_account"])
                posts = list_posts(handle, limit)
                if others(posts):
                    raise RuntimeError("it belongs to someone else now")
            if posts is not None and _incomplete(con, row, posts, known(posts), limit, cfg):
                con.execute("UPDATE accounts SET short_at=COALESCE(short_at,?) WHERE platform='tiktok' AND handle=?", (time.time(), handle))
                posts, err = None, f"@{handle}: TikTok listed only {len(posts)} posts and stopped before the known ones; asking again"
        except (RuntimeError, subprocess.TimeoutExpired) as e:
            # Saving the first page would make the next poll stop at those
            # newly known posts and permanently miss the rest of the gap.
            posts, err = None, f"@{handle} incomplete catch-up: {e}"
        if posts is None:
            errors.append(err)
            with db.tx(con):
                db.log(con, "poll", err, "warn")
            continue
        now = time.time()
        backfill = not row["backfilled"] and row["role"] in ("recitation", "background")
        wanted = most_viewed(posts, row, cfg) if backfill else None
        with db.tx(con):
            for p in posts:
                item_id = f"tiktok:{p['id']}"
                if p.get("view_count") is not None:
                    con.execute("UPDATE items SET views=? WHERE item_id=?", (p["view_count"], item_id))
                if con.execute("SELECT 1 FROM items WHERE item_id=?", (item_id,)).fetchone():
                    continue
                duration = p.get("duration")
                state, reason = "listed", None
                if duration is not None and not (cfg["min_seconds"] <= duration <= cfg["max_seconds"]):
                    state, reason = "skipped", f"length {duration}s outside {cfg['min_seconds']}-{cfg['max_seconds']}s"
                elif wanted is not None and p["id"] not in wanted and not (
                        row["polled_at"] and (p.get("timestamp") or 0) >= row["polled_at"]):   # newer than the first look: new, not unpopular
                    state, reason = "skipped", "older post, not among the account's most viewed"
                url = f"https://www.tiktok.com/@{handle}/video/{p['id']}"
                con.execute("INSERT INTO items(item_id,platform,handle,url,posted_at,duration,caption,state,reason,"
                            "created_at,updated_at,views) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                            (item_id, "tiktok", handle, url, p.get("timestamp"), duration,
                             p.get("description") or p.get("title"), state, reason, now, now, p.get("view_count")))
                added += state == "listed"
            con.execute("UPDATE accounts SET polled_at=?, short_at=NULL, backfilled=? WHERE platform='tiktok' AND handle=?",
                        (now, int(row["role"] in ("recitation", "background")), handle))
    if not handles and len(errors) > len(rows) / 2:      # no internet, or TikTok refuses: not a poll (tick asks again later)
        import posting
        raise RuntimeError(f"{len(errors)} of {len(rows)} accounts could not be listed" + ("" if posting.online() else ": no internet"))
    with db.tx(con):
        # Only a full poll moves the next one (run.tick reads the last "poll").
        db.log(con, "poll-new" if handles else "poll", f"{added} new posts listed from {len(rows)} accounts, {len(errors)} errors")
    return {"added": added, "errors": errors}


def download(con, item: dict) -> Path:
    """Fetch one listed post (best non-watermarked playback file) and return its path."""
    return record(con, item, fetch(item))


def fetch(item: dict) -> tuple[Path, dict]:
    """The download alone (no database use, so it can run in a worker thread)."""
    if item["item_id"].startswith(("pexels:", "pixabay:")):
        import stock
        return stock.fetch(item)
    from media import sha256
    cfg = db.config()["intake"]
    DOWNLOADS.mkdir(parents=True, exist_ok=True)
    stem = item["item_id"].replace(":", "-")
    # A worker may have finished while its predecessor was still sorting.
    # Never trust an interrupted --no-part download by filename alone.
    receipt = DOWNLOADS / f"{stem}.complete.json"
    if receipt.is_file():
        try:
            saved = json.loads(receipt.read_text(encoding="utf-8"))
            path = DOWNLOADS / saved["name"]
            if (path.parent == DOWNLOADS and path.stem == stem and saved["url"] == item["url"]
                    and 0 < path.stat().st_size <= cfg["max_download_mb"] * 1024**2
                    and sha256(path) == saved["sha256"]):
                return path, saved["meta"]
        except (OSError, ValueError, KeyError, TypeError):
            pass  # stale receipt or interrupted cleanup, fetch again
    for old in DOWNLOADS.glob(stem + ".*"):
        old.unlink()
    out = subprocess.run([*YTDLP, "--no-playlist", "--max-filesize", f"{cfg['max_download_mb']}M",
                          "-f", "b[format_id!=download][vcodec!=none][acodec!=none]",
                          "-S", "res:1080,vcodec:h264", "--no-part", "--no-mtime", "--write-info-json",
                          "-o", str(DOWNLOADS / f"{stem}.%(ext)s"), item["url"]],
                         capture_output=True, text=True, timeout=900)
    if out.returncode and "Requested format is not available" in out.stderr:
        # A photo post (slideshow): yt-dlp offers only its sound. The recitation is still
        # usable; the photos are not reachable this way, so it is sorted as audio only.
        out = subprocess.run([*YTDLP, "--no-playlist", "--max-filesize",
                              f"{cfg['max_download_mb']}M", "-f", "audio", "--no-part", "--no-mtime", "--write-info-json",
                              "-o", str(DOWNLOADS / f"{stem}.%(ext)s"), item["url"]],
                             capture_output=True, text=True, timeout=900)
    media = [p for p in DOWNLOADS.glob(stem + ".*") if p.suffix not in (".json",)]
    if not media and "larger than max-filesize" in out.stdout:
        raise TooLarge(f"over the {cfg['max_download_mb']} MB download limit (max_download_mb)")
    if out.returncode or len(media) != 1 or not media[0].stat().st_size:
        raise RuntimeError(f"yt-dlp could not download {item['url']}: {out.stderr.strip()[-300:]}")
    if media[0].stat().st_size > cfg["max_download_mb"] * 1024**2:       # its length was not announced
        media[0].unlink()
        raise TooLarge(f"over the {cfg['max_download_mb']} MB download limit (max_download_mb)")
    info = DOWNLOADS / f"{stem}.info.json"
    meta = {}
    if info.exists():
        meta = json.loads(info.read_text(encoding="utf-8"))
        info.unlink()
        if "watermark" in str(meta.get("format_note", "")).lower():
            media[0].unlink(missing_ok=True)
            raise RuntimeError("only a watermarked file was offered")
    # Retain only the fields needed by record(), never signed playback URLs.
    meta = {key: meta.get(key) for key in ("description", "duration")}
    tmp = receipt.with_suffix(".tmp")
    tmp.write_text(json.dumps({"name": media[0].name, "url": item["url"],
                               "sha256": sha256(media[0]), "meta": meta}), encoding="utf-8")
    tmp.replace(receipt)
    return media[0], meta


def record(con, item: dict, fetched: tuple[Path, dict]) -> Path:
    path, meta = fetched
    if meta:
        with db.tx(con):
            con.execute("UPDATE items SET caption=?, duration=COALESCE(duration,?) WHERE item_id=?",
                        (meta.get("description") or item.get("caption"), meta.get("duration"), item["item_id"]))
    return path


def settle_roles(con) -> list[str]:
    """Decide what each account is now, from its ten newest sorted posts, so an account that
    changed what it posts changes with it.

    recitation: any recitation among them, or held clips not outnumbered by clean scenes;
    background: no recitation and two or more clean scenes (or the user listed it in config
                background_accounts); its later posts are checked on their cover for
                burned-in text before any download;
    other: neither, in a new account or in all ten posts (re-probed every reprobe_days).
    The role only sets how much is fetched: every post is still judged by its own sound."""
    cfg = db.config()
    approved = set(cfg.get("background_accounts") or [])
    changed = []
    for row in con.execute("SELECT handle, role FROM accounts WHERE platform='tiktok'").fetchall():
        h = row["handle"]
        if h in approved:
            role = "background"
        else:
            kinds = [r["kind"] for r in con.execute(
                "SELECT kind FROM items WHERE handle=? AND state IN ('sorted','failed') "
                "ORDER BY posted_at DESC LIMIT 10", (h,))]
            pending = con.execute("SELECT COUNT(*) FROM items WHERE handle=? AND state='listed'", (h,)).fetchone()[0]
            if "recitation" in kinds or 0 < kinds.count("review") >= kinds.count("background"):
                role = "recitation"
            elif kinds.count("background") >= 2:
                role = "background"
            elif kinds.count("none") == 10 or (row["role"] in ("probe", "other") and kinds and not pending):
                role = "other"
            else:
                role = row["role"]
        if role != row["role"]:
            with db.tx(con):
                # Its most viewed posts are fetched once, when it is first recognised.
                con.execute("UPDATE accounts SET role=?, backfilled=CASE WHEN role IN ('probe','other') THEN 0 "
                            "ELSE backfilled END WHERE platform='tiktok' AND handle=?", (role, h))
                db.log(con, "roles", f"@{h}: {row['role']} -> {role}")
            changed.append(f"{h}:{role}")
    return changed


def fetch_covers(urls: list[str], folder: Path) -> dict[str, Path]:
    """Cover images (JPEG) of posts, without their videos; {url: path} for the ones that came."""
    if not urls:
        return {}
    folder.mkdir(parents=True, exist_ok=True)
    subprocess.run([*YTDLP, "--ignore-errors", "--skip-download", "--write-thumbnail", "--convert-thumbnails",
                    "jpg", "-o", str(folder / "%(id)s.%(ext)s"), *urls], capture_output=True, text=True,
                   timeout=60 + 15 * len(urls))
    out = {}
    for u in urls:
        path = folder / f"{u.rstrip('/').rsplit('/', 1)[-1]}.jpg"
        if path.exists() and path.stat().st_size > 1000:
            out[u] = path
    return out


class TooLarge(RuntimeError):
    """Asking again gives the same file."""


def fail(con, item_id: str, step: str, error: str) -> None:
    """Try the post again later; after four tries give up. A try counts only when other posts
    got through since this one's last: with no internet or no GPU nothing does, and a queue
    must outlive that."""
    row = con.execute("SELECT attempts, updated_at FROM items WHERE item_id=?", (item_id,)).fetchone()
    before = row["attempts"] if row else 0
    # Known recordings are sorted without the engine, so they do not show that the GPU works.
    known = "AND reason NOT LIKE '%same recording as%' AND reason NOT LIKE 'duplicate audio%'" if step == "engine" else ""
    works = con.execute(f"SELECT 1 FROM items WHERE state='sorted' AND updated_at>? {known} LIMIT 1",
                        (row["updated_at"] if row else 0,)).fetchone()
    # The judge's faults are never the post's, nor is a GPU another program has filled: a long clip
    # can find no room again and again while short ones pass.
    machine = step == "captions" or step == "engine" and re.search(r"out of memory|OutOfMemory|ALLOC_FAILED", error)
    attempts = before + 1 if works and not machine else before
    now = time.time()
    with db.tx(con):
        if attempts > len(RETRY_WAITS) and con.execute("SELECT 1 FROM audio WHERE item_id=?", (item_id,)).fetchone():
            # cut off after its recitation was approved and stored, and the post is gone since
            con.execute("UPDATE items SET state='sorted', kind='recitation', reason='stored before it was cut off', "
                        "attempts=?, updated_at=? WHERE item_id=?", (attempts, now, item_id))
        elif attempts > len(RETRY_WAITS):
            con.execute("UPDATE items SET state='failed', reason=?, attempts=?, updated_at=? WHERE item_id=?",
                        (f"{step}: {error}"[:500], attempts, now, item_id))
        else:
            con.execute("UPDATE items SET attempts=?, next_try_at=?, reason=?, updated_at=? WHERE item_id=?",
                        (attempts, now + RETRY_WAITS[max(attempts, 1) - 1], f"{step}: {error}"[:500], now, item_id))
        db.log(con, step, f"{item_id}: {error}", "warn")


def refetch(con, audio_id: str, why: str) -> None:
    """A stored recitation that is damaged leaves the library and its post is sorted again. When
    only its engine job is damaged, the sound itself is what is sorted, so the post is not needed."""
    from media import sha256
    a = con.execute("SELECT a.*, i.url FROM audio a JOIN items i USING(item_id) WHERE audio_id=?", (audio_id,)).fetchone()
    path, stem = Path(a["path"]), a["item_id"].replace(":", "-")
    alone = con.execute("SELECT COUNT(*) FROM audio WHERE item_id=?", (a["item_id"],)).fetchone()[0] == 1
    if alone and path.is_file() and sha256(path) == audio_id:
        DOWNLOADS.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, DOWNLOADS / (stem + path.suffix))
        (DOWNLOADS / f"{stem}.complete.json").write_text(json.dumps(
            {"name": stem + path.suffix, "url": a["url"], "sha256": audio_id, "meta": {}}), encoding="utf-8")
    with db.tx(con):
        db.forget_audio(con, audio_id)
        con.execute("DELETE FROM heard WHERE item_id=?", (a["item_id"],))      # or it would be taken for a repost of itself
        con.execute("UPDATE items SET state='listed', attempts=0, next_try_at=0 WHERE item_id=?", (a["item_id"],))
        db.log(con, "library", f"{audio_id[:12]} {why}; its post is sorted again", "warn")
    path.unlink(missing_ok=True)
    shutil.rmtree(a["job_dir"], ignore_errors=True)
