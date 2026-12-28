"""Optional backgrounds from Pexels and Pixabay, each off until `stock` in the settings turns
it on, with the person's own free key from .env (PEXELS_API_KEY, PIXABAY_API_KEY).

Once a day it looks through the listed searches and queues a few clips as posts of the account
"stock:pexels" or "stock:pixabay". From there they are treated like any other background: the
same download queue, on-screen text check, look matching and clean-up. Their sound is dropped
at once, so they never reach the engine. The maker and the site are credited in the caption
of a video that uses one, as both sites ask.

Both sites forbid copying their collections, and Pixabay asks for a day's cache, so this takes
a handful a day, keeps every answer for 24 hours and stops for the day when a limit is hit.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import db
import intake
import media
import reciter

SITES = {"pexels": ("Pexels", "PEXELS_API_KEY", ("pexels.com", "vimeo.com")),
         "pixabay": ("Pixabay", "PIXABAY_API_KEY", ("pixabay.com",))}
CACHE = db.DATA / "stock"
DAY = 24 * 3600
PAGES = 3                 # result pages read per search and day, at most
AGENT = {"User-Agent": "Mozilla/5.0 (compatible; video-fetch/1.0)"}


def handle(site: str) -> str:
    return f"stock:{site}"            # no TikTok name contains a colon


def step(con, now: bool = False) -> int:
    """Queue new clips from every site that is on, once a day (or `now`). Returns how many."""
    cfg = db.config()["stock"]
    last = con.execute("SELECT MAX(at) FROM events WHERE step='stock-look'").fetchone()[0] or 0
    look = now or time.time() - last > DAY
    if look and any(cfg[site] for site in SITES):
        db.log(con, "stock-look", "looking for stock clips")      # also when it fails: one try a day
    added = 0
    for site, (name, key_name, _) in SITES.items():
        on = bool(cfg[site])
        with db.tx(con):
            if on:
                con.execute("INSERT INTO accounts(platform,handle,source,role,backfilled,added_at) "
                            "VALUES(?,?,'stock','background',1,?) ON CONFLICT(platform,handle) DO UPDATE SET active=1",
                            (site, handle(site), time.time()))
            else:                     # its clips stay on disk but are not used while it is off
                con.execute("UPDATE accounts SET active=0 WHERE platform=? AND handle=?", (site, handle(site)))
        if not on or not look:
            continue
        key = reciter._env().get(key_name)
        if not key:
            db.log(con, "stock", f"{name} is on but {key_name} is not in .env", "warn")
            continue
        try:
            n = _queue(con, site, key, cfg)
        except (RuntimeError, OSError, ValueError, KeyError, TypeError) as e:
            db.log(con, "stock", f"{name}: {e}", "warn")
            continue
        db.log(con, "stock", f"{n} new clips from {name}")
        added += n
    return added


def _queue(con, site: str, key: str, cfg: dict) -> int:
    waiting = con.execute("SELECT (SELECT COUNT(*) FROM backgrounds WHERE handle=? AND uses=0 AND judged<2) + "
                          "(SELECT COUNT(*) FROM items WHERE handle=? AND state='listed')",
                          (handle(site), handle(site))).fetchone()[0]
    want = min(cfg["new_per_day"], cfg["keep_unused"] - waiting)
    searches = cfg["searches"]
    if want <= 0 or not searches:
        return 0
    shift = int(time.time() // DAY) % len(searches)          # another search comes first each day
    seconds, added = db.config()["sorting"]["background_min_seconds"], 0
    for query in searches[shift:] + searches[:shift]:
        taken = 0
        for page in range(1, PAGES + 1):
            clips = search(site, key, query, cfg["shape"], page)
            for c in clips:
                item_id = f"{site}:{c['id']}"
                if (c["seconds"] < seconds or not _wanted_shape(c, cfg["shape"]) or not _from(site, c["link"])
                        or con.execute("SELECT 1 FROM items WHERE item_id=?", (item_id,)).fetchone()):
                    continue
                now = time.time()
                with db.tx(con):      # `cover` is set: there is no post cover to check first
                    con.execute("INSERT INTO items(item_id,platform,handle,url,posted_at,duration,caption,state,media,"
                                "cover,created_at,updated_at) VALUES(?,?,?,?,?,?,?,'listed',?,'unavailable',?,?)",
                                (item_id, site, handle(site), c["page"], now, c["seconds"],
                                 f"{c['maker']} on {SITES[site][0]}", c["link"], now, now))
                added, taken = added + 1, taken + 1
                if added >= want:
                    return added
                if taken * len(searches) >= want:
                    break             # leave room for the other searches
            if taken or not clips:
                break
    return added


def _wanted_shape(clip: dict, shape: str) -> bool:
    return shape == "any" or (clip["height"] > clip["width"]) == (shape == "portrait")


def _from(site: str, link: str) -> bool:
    url = urllib.parse.urlparse(link)
    host = url.hostname or ""
    return url.scheme == "https" and any(host == d or host.endswith("." + d) for d in SITES[site][2])


def search(site: str, key: str, query: str, shape: str, page: int) -> list[dict]:
    """One page of results as {id, page, link, width, height, seconds, maker}."""
    if site == "pexels":
        q = {"query": query, "page": page, "per_page": 40}
        if shape != "any":
            q["orientation"] = shape
        data = _ask(site, "https://api.pexels.com/v1/videos/search", q, {"Authorization": key})
        found = [(v, (v.get("user") or {}).get("name"), v.get("url"),
                  [(f.get("width"), f.get("height"), f.get("link")) for f in v.get("video_files") or []
                   if f.get("file_type") == "video/mp4"]) for v in data.get("videos") or []]
    else:
        q = {"q": query, "page": page, "per_page": 100, "video_type": "film", "safesearch": "true"}
        data = _ask(site, "https://pixabay.com/api/videos/", q, secret={"key": key})
        found = [(v, v.get("user"), v.get("pageURL"),
                  [(f.get("width"), f.get("height"), f.get("url")) for f in (v.get("videos") or {}).values()])
                 for v in data.get("hits") or []]
    out = []
    for v, maker, page_url, files in found:
        best = _best([f for f in files if all(f)])
        if best and page_url:
            out.append({"id": int(v["id"]), "page": page_url, "seconds": float(v.get("duration") or 0),
                        "maker": _name(maker), "width": best[0], "height": best[1], "link": best[2]})
    return out


def _best(files: list[tuple]) -> tuple | None:
    """The smallest version that fills the frame (1080 across), else the largest from 720 up."""
    full = [f for f in files if min(f[0], f[1]) >= 1080]
    if full:
        return min(full, key=lambda f: f[0] * f[1])
    return max((f for f in files if min(f[0], f[1]) >= 720), key=lambda f: f[0] * f[1], default=None)


def _name(text: str | None) -> str:
    """A maker's name for our caption: letters, digits and plain punctuation only."""
    return " ".join(re.sub(r"[^\w .'-]", " ", text or "").split())[:60] or "a creator"


def _ask(site: str, url: str, query: dict, headers: dict | None = None, secret: dict | None = None) -> dict:
    """One API request, answered from disk for 24 hours. The key is in neither the file nor any message."""
    kept = CACHE / (hashlib.sha256(f"{url}?{urllib.parse.urlencode(query)}".encode()).hexdigest()[:24] + ".json")
    if kept.exists() and time.time() - kept.stat().st_mtime < DAY:
        return json.loads(kept.read_text(encoding="utf-8"))
    request = urllib.request.Request(f"{url}?{urllib.parse.urlencode({**query, **(secret or {})})}",
                                     headers={**AGENT, **(headers or {})})
    try:
        with urllib.request.urlopen(request, timeout=30) as r:
            data = json.load(r)
    except urllib.error.HTTPError as e:
        why = {429: "its request limit is reached", 401: "it refused the key", 403: "it refused the key"}
        raise RuntimeError(why.get(e.code, f"it answered with error {e.code}") + "; next try tomorrow") from None
    except (urllib.error.URLError, TimeoutError):
        raise RuntimeError("it could not be reached; next try tomorrow") from None
    CACHE.mkdir(parents=True, exist_ok=True)
    for old in CACHE.glob("*.json"):
        if time.time() - old.stat().st_mtime > DAY:
            old.unlink()
    kept.write_text(json.dumps(data), encoding="utf-8")
    return data


def fetch(item: dict) -> tuple[Path, dict]:
    """Download one queued clip and drop its sound (runs in intake's download threads)."""
    if not _from(item["platform"], item["media"] or ""):
        raise RuntimeError(f"no usable download link for {item['item_id']}")
    cap = db.config()["intake"]["max_download_mb"] * 1024 ** 2
    intake.DOWNLOADS.mkdir(parents=True, exist_ok=True)
    stem = item["item_id"].replace(":", "-")
    raw, out = intake.DOWNLOADS / f"{stem}.raw", intake.DOWNLOADS / f"{stem}.mp4"
    try:
        with urllib.request.urlopen(urllib.request.Request(item["media"], headers=AGENT), timeout=60) as r, \
                raw.open("wb") as f:
            while block := r.read(1 << 20):
                f.write(block)
                if f.tell() > cap:
                    raise RuntimeError(f"larger than max_download_mb: {item['url']}")
        media.run(["-i", str(raw), "-map", "0:v:0", "-an", "-c", "copy", "-movflags", "+faststart", str(out)])
    finally:
        raw.unlink(missing_ok=True)
    return out, {}


def credits(con, bg_ids: list[str]) -> str:
    """Who made the stock clips among these backgrounds, or '' when there are none."""
    makers = [r[0] for bg in dict.fromkeys(bg_ids) for r in con.execute(
        "SELECT i.caption FROM backgrounds b JOIN items i USING(item_id) WHERE b.bg_id=? AND i.platform IN "
        "('pexels','pixabay')", (bg,))]
    return "Background video: " + ", ".join(dict.fromkeys(makers)) if makers else ""
