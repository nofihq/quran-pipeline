"""What the three publishers share: stopping for a person, and the cover picture.

Each publisher fills the page a person uses, in the flow's own signed-in Chrome on the
invisible display. Nothing here solves a CAPTCHA or a verification: it stops, saves a
screenshot, and the platform waits for the user while the others go on.
"""
from __future__ import annotations

import html
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
import unicodedata
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

import browser
import db

CHALLENGE = '[id*="captcha" i]:visible, [class*="captcha" i]:visible, iframe[src*="captcha" i]:visible'
CHECK_TEXT = re.compile(r"Drag the puzzle|verify to continue|Select all images|verify you are human|Verify it.s you|"
                        r"Confirm it.s you|suspicious (login|activity)|We suspect automated behavior|"
                        r"Help us confirm", re.I)
SIGN_IN = re.compile(r"/login|/challenge/|/accounts/(login|suspended)|accounts\.google\.com|/checkpoint/", re.I)


class NeedsUser(RuntimeError):
    pass


class Challenge(NeedsUser):
    """The platform wants the user to sign in or prove it: nothing signed in runs there until then."""


class Limit(RuntimeError):
    """The site takes no more uploads today. That lifts by itself."""


def pause(con, platform: str, reason: str) -> None:
    with db.tx(con):
        con.execute("INSERT INTO paused(platform,reason,at) VALUES(?,?,?) ON CONFLICT(platform) DO NOTHING", (platform, reason, time.time()))
    tell(con, platform, reason)


def paused(con, platform: str) -> bool:
    return con.execute("SELECT 1 FROM paused WHERE platform=?", (platform,)).fetchone() is not None


sent = False        # the final click of the current post was made: from here a failure may still have posted it
on_click = None     # called with the list's count and the video's address, to be on record if the power goes
right_time = None   # called before every click that can publish; raises when the video may not go out now


def in_time(at: datetime | None = None) -> None:
    if at and time.time() > at.timestamp() - 15 * 60:
        raise RuntimeError(f"too late to schedule for {at:%d %b %H:%M}")
    if right_time:
        right_time()


def sending(before: int, url: str | None = None, at: datetime | None = None) -> None:
    """Each publisher calls this right before its final click. The computer may have slept since the
    time was filled in: one that is (nearly) past is not sent, as a site could post it at once."""
    global sent
    in_time(at)
    if on_click:
        on_click(before, url)
    sent = True


@contextmanager
def awake():
    """Ask the computer not to go to sleep during a post. Refused or not available: go on without."""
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


def online(platform: str) -> bool:
    """The platform's site can be reached. Without this an outage would look like failing posts."""
    try:
        socket.create_connection((f"www.{platform}.com", 443), timeout=10).close()
        return True
    except OSError:
        return False


popups = False      # only the real program (run.py) turns them on: tests and tools stay silent


def tell(con, platform: str, reason: str) -> None:
    """A desktop notification, only for what the user must settle: a sign-in, a CAPTCHA, or a site that
    keeps failing. It waits for its click in a unit of its own, as this run ends long before."""
    shown = not popups
    if popups:
        unit = f"quran-flow-notice-{platform}"         # one per platform: while it waits, or its window is open, a second does not start
        try:
            shown = subprocess.run(["systemctl", "--user", "is-active", "--quiet", unit], timeout=20).returncode == 0 or subprocess.run(
                ["systemd-run", "--user", "--collect", "--quiet", f"--unit={unit}", sys.executable,
                 str(Path(__file__).with_name("run.py")), "notice", platform, reason[:200]], capture_output=True, timeout=20).returncode == 0
        except (OSError, subprocess.SubprocessError):
            pass                        # no desktop session; `run.py status` shows it as well
    if shown:
        with db.tx(con):
            db.log(con, "remind", platform)            # the next one in a day


def notice(platform: str, reason: str) -> bool:
    """Show the notification and wait. True when it was clicked."""
    name = {"tiktok": "TikTok", "instagram": "Instagram", "youtube": "YouTube"}[platform]
    shown = subprocess.run(["notify-send", "-a", "Quran flow", "-A", "default=Open", "-A", f"open=Open {name}", f"{name} posting has stopped",
                            f"{html.escape(reason)}\nClick to open {name}. Posting goes on when you close that window."],
                           capture_output=True, text=True)
    return shown.stdout.strip() in ("default", "open")


def guard(page, platform: str, label: str) -> None:
    """Raise NeedsUser when the page asks for a sign-in or a verification."""
    for attempt in range(3):
        try:
            asked = bool(SIGN_IN.search(page.url)) or any(
                frame.locator(CHALLENGE).count() or frame.get_by_text(CHECK_TEXT).first.is_visible() for frame in page.frames)
            break
        except Exception as exc:                   # a frame that is just being replaced cannot be read
            if attempt == 2:
                raise (NeedsUser if sent else RuntimeError)(f"could not verify the {platform} page") from exc
            time.sleep(1)
    if asked:
        shot = browser.shot(page, f"{platform}-challenge-{label}")
        raise Challenge(f"{platform} asked for a sign-in or verification ({label}); screenshot {shot}")


ACCOUNTS = db.DATA / "accounts.json"


def signed_in_as(page, platform: str) -> set[str]:
    """The account the open page belongs to; empty when the page does not say, more than one name
    when it names others as well."""
    try:
        if platform == "youtube":
            return set(re.findall(r"studio\.youtube\.com/channel/(UC[\w-]+)", page.url))
        html = page.content().replace("&quot;", '"')
        if platform == "instagram":
            return {m[1] for m in re.finditer(r'"xdt_viewer"\s*:\s*\{\s*"user"\s*:\s*\{.{0,3000}?"username"\s*:\s*"([\w.]+)"', html, re.S)}
        # a public page names its owner too, but the signed-in user first and under this key
        if '"webapp.app-context"' in html:
            own = re.search(r'"webapp\.app-context"(?:(?!"webapp\.).)*?"uniqueId"\s*:\s*"([\w.]+)"', html, re.S)
            return {own[1]} if own else set()
        return set(re.findall(r'"uniqueId"\s*:\s*"([\w.]+)"', html))
    except Exception:  # noqa: BLE001 - a page that is just being replaced
        return set()


def own_account(page, platform: str, must: bool = False) -> None:
    """Only one account per platform: after an expired sign-in someone may sign in with another.
    Before an upload the page `must` say whose it is; lists are also read on pages that do not.
    TikTok's is in the settings; the others' are the ones first seen (data/flow/accounts.json)."""
    who = signed_in_as(page, platform)
    for _ in range(5 if must else 0):
        if len(who) == 1:
            break
        page.wait_for_timeout(2000)
        who = signed_in_as(page, platform)
    known = json.loads(ACCOUNTS.read_text(encoding="utf-8")) if ACCOUNTS.exists() else {}
    mine = db.config()["tiktok_self"] if platform == "tiktok" else known.get(platform)
    if len(who) != 1 and must:
        raise RuntimeError(f"{platform} does not show which account is signed in")
    if not who:
        print(f"{platform} does not show which account is signed in; going on")
    elif mine and mine.lower() not in {w.lower() for w in who}:
        raise Challenge(f"{platform} is signed in as {', '.join(sorted(who))}, not {mine}: sign in with that one, or change it in "
                        + ("config/flow.json (tiktok_self)" if platform == "tiktok" else str(ACCOUNTS)))
    elif not mine and len(who) == 1:
        tmp = ACCOUNTS.with_suffix(".tmp")
        tmp.write_text(json.dumps({**known, platform: next(iter(who))}, indent=1), encoding="utf-8")
        tmp.replace(ACCOUNTS)


def _number(text: str) -> int:
    n = float(re.sub(r"[^\d.]", "", text) or 0)
    return round(n * {"K": 1e3, "M": 1e6}.get(text[-1].upper(), 1))


def _open(page, platform: str, address: str) -> None:
    page.goto(address, wait_until="domcontentloaded", timeout=90000)
    page.wait_for_timeout(7000)
    guard(page, platform, "list")


def _youtube_row(page, url: str | None) -> str:
    """What YouTube Studio's list says of this video; empty when it is not in it."""
    channel, video = json.loads(ACCOUNTS.read_text(encoding="utf-8"))["youtube"], re.search(r"([\w-]{11})/?(?:[?&#].*)?$", url or "")
    if not video:
        raise RuntimeError("the video's address on YouTube is not known")
    unread = []
    for tab in ("short", "upload"):
        try:
            _open(page, "youtube", f"https://studio.youtube.com/channel/{channel}/videos/{tab}")
        except NeedsUser:
            raise
        except Exception:  # noqa: BLE001 - the video may be in the other one
            unread.append(tab)
            continue
        rows = page.locator("ytcp-video-row").all()
        # a tab that did not load says nothing about the video; an empty one has words of its own
        if not rows and not re.search(r"will show up here|No content", page.locator("body").inner_text()):
            unread.append(tab)
        for row in rows:
            if video[1] in row.evaluate("row => row.outerHTML"):     # a link, or only the picture's address
                return row.inner_text()
    if unread:
        raise RuntimeError(f"YouTube's list of videos did not load ({', '.join(unread)})")
    return ""


def listed(page, platform: str, caption: str, url: str | None = None) -> int | None:
    """How far the account's own list of published videos counts this one: a new video raises the
    number. None when the list cannot be read. (Seen on the real pages, 23 December 2026.) A post the
    user makes by hand in the same minutes would count too: accepted, since nobody else posts there."""
    if platform == "youtube":                          # its own row, by the video's id
        return int(bool(re.search(r"^\s*Public\s*$", _youtube_row(page, url), re.M))) if url else None
    known = json.loads(ACCOUNTS.read_text(encoding="utf-8")) if ACCOUNTS.exists() else {}
    if platform == "instagram" and not known.get(platform):
        return None
    _open(page, platform, "https://www.tiktok.com/tiktokstudio/content" if platform == "tiktok" else
          f"https://www.instagram.com/{known[platform]}/")
    text = page.locator("body").inner_text()
    n = re.search(r"^Posts\s+([\d.,]+[KM]?)\s*$" if platform == "tiktok" else r"^([\d.,]+[KM]?)\s+posts?\s*$", text, re.M)
    if not n:
        return None
    title = " ".join(caption.split("\n")[0].split())    # a count like "1.2K" stands still: TikTok's list has the words too
    return _number(n[1]) + (" ".join(text.split()).count(title) if platform == "tiktok" else 0)


def clock(when: float) -> datetime:
    """A posting time as the sites' own schedulers show it: the computer's time zone, in steps of five minutes."""
    at = datetime.fromtimestamp(when).astimezone()
    return at.replace(minute=at.minute - at.minute % 5, second=0, microsecond=0)


def _offset(zone: str) -> int:
    """Minutes from Greenwich in "(GMT-5", "(GMT+05:30" or "-0330"; plain "(GMT" is 0."""
    m = re.search(r"([+-])(\d\d?):?(\d\d)?", zone)
    return int(f"{m[1]}1") * (int(m[2]) * 60 + int(m[3] or 0)) if m else 0


def _scrolled(page, read, enough) -> str:
    """What `read` gives while the page is scrolled down, until `enough` is found in it."""
    seen = ""
    for _ in range(12):
        seen += " " + " ".join(read().split())
        if enough(seen):
            break
        page.mouse.move(680, 500)
        page.mouse.wheel(0, 2500)
        page.wait_for_timeout(1500)
    return seen


def found(page, platform: str, caption: str, at: datetime, url: str | None = None) -> str:
    """What became of a video given to the site's own scheduler: "scheduled", "posted", or "" when neither
    list has it. Raises when a list cannot be read. (Seen on the real pages, 24 December 2026.)"""
    text, due = " ".join(caption.split()), datetime.now().astimezone() >= at
    time_of_day = f"{int(f'{at:%I}')}:{at:%M %p}"
    if platform == "youtube":
        row = _youtube_row(page, url)
        return next((state for word, state in (("Public", "posted"), ("Scheduled", "scheduled"))
                     if re.search(rf"^\s*{word}\s*$", row, re.M)), "")
    if platform == "tiktok":
        _open(page, platform, "https://www.tiktok.com/tiktokstudio/content")
        days = "|".join(f"{d:%b} {d.day}, (?:{d.year},? )?" for d in (at, at + timedelta(minutes=30)))      # or just after midnight
        row = re.compile(re.escape(text) + rf" (?:{days})(\d+:\d\d [AP]M)( \(GMT[^)]*)?")
        seen = _scrolled(page, page.locator("body").inner_text, row.search)
        if not re.search(r"\bPosts [\d.,]+[KM]?\b", seen):
            raise RuntimeError("TikTok's list of posts cannot be read")
        # A time zone stands only behind the time of a post that is still to come.
        rows = row.findall(seen)
        # The site may name today's offset for a day after a clock change: the time of day is the one that counts.
        ours = {_offset(f"{d:%z}") for d in (at, datetime.now().astimezone())}
        if any(when == time_of_day and _offset(zone) in ours for when, zone in rows if zone):
            return "scheduled"
        return "posted" if due and any(not zone for _, zone in rows) else ""
    if due:
        _open(page, platform, f"https://www.instagram.com/{json.loads(ACCOUNTS.read_text(encoding='utf-8'))[platform]}/")
        if not re.search(r"^[\d.,]+[KM]?\s+posts?\s*$", page.locator("body").inner_text(), re.M):
            raise RuntimeError("the Instagram profile cannot be read")
        pictures = lambda: " ".join(page.locator("main img[alt]").evaluate_all("all => all.slice(0, 40).map(i => i.alt)"))  # noqa: E731; an older one may have the same words
        return "posted" if text in _scrolled(page, pictures, lambda seen: text in seen) else ""
    _open(page, platform, "https://www.instagram.com/scheduled_content/")
    for _ in range(3):                                 # a calendar, one week at a time
        week = " ".join(page.locator("main").inner_text().split())
        if "Schedule content" not in week:
            raise RuntimeError("Instagram's scheduled posts cannot be read")
        if f"{text} {time_of_day}" in week:
            return "scheduled"
        page.get_by_role("button", name="Next week").first.click(timeout=15000)
        page.wait_for_timeout(5000)
    return ""


def before_posting(ctx, platform: str, caption: str) -> int:
    """The list as it is now. A list that cannot be read could not confirm the post either: stop here."""
    page = ctx.new_page()
    for _ in range(3):
        if (n := listed(page, platform, caption)) is not None:
            page.close()
            return n
    browser.shot(page, f"{platform}-list-unreadable")
    raise RuntimeError(f"the list of published videos on {platform} cannot be read")


def confirm(ctx, platform: str, caption: str, before: int, url: str | None = None, seconds: int = 300,
            at: datetime | None = None) -> str:
    """After the final click: the screenshot of the list that now has the video. Only the list counts,
    never a message, whose words may change or belong to something else. Looked at in a tab of its
    own, so the page that posts is not disturbed."""
    page, deadline = ctx.new_page(), time.monotonic() + seconds
    while True:
        try:
            if at:
                now = before + bool(found(page, platform, caption, at, url))
            else:
                now = listed(page, platform, caption, url)
        except NeedsUser:
            raise
        except Exception:  # noqa: BLE001 - a page that did not load is looked at again
            now = None
        if now is not None and now > before:
            return str(browser.shot(page, f"{platform}-{'scheduled' if at else 'posted'}"))
        if time.monotonic() > deadline:
            browser.shot(page, f"{platform}-not-listed")
            raise NeedsUser(f"the final button was clicked, but the video is not in the list on {platform}")
        page.wait_for_timeout(15000)


def holds(editor, text: str) -> bool:
    """The page's text box has exactly this text (line breaks and invisible marks aside)."""
    plain = lambda s: "".join(c for c in s if unicodedata.category(c) != "Cf").split()
    return plain(editor.inner_text()) == plain(text)


def write(page, editor, text: str, escape: bool = False, tries: int = 3) -> None:
    """Fill a platform's text box and read it back: TikTok's sometimes drops the hashtag line
    (seen 22 December 2026). `escape` closes a suggestion list after each line."""
    for _ in range(tries):
        editor.click(timeout=15000)
        page.keyboard.press("Control+A")
        page.keyboard.press("Delete")
        for i, line in enumerate(text.split("\n")):
            if i:
                page.keyboard.press("Shift+Enter")
            if line:
                page.keyboard.insert_text(line)
            page.wait_for_timeout(400)
            if escape:
                page.keyboard.press("Escape")
        page.wait_for_timeout(800)
        if holds(editor, text):
            return
    raise RuntimeError("the page did not take the caption")


def cover(video: Path, out: Path, duration: float) -> Path:
    """The brightest, clearest of nine moments as a JPEG (brightness times contrast: a cross-fade
    is bright but flat). The video opens on black, and every platform would otherwise take
    that first frame as the cover."""
    best, level = None, -1.0
    for t in np.linspace(0.12, 0.75, 9) * duration:
        raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{t:.2f}", "-i", str(video), "-frames:v", "1",
                              "-vf", "scale=64:64,format=gray", "-f", "rawvideo", "-"], capture_output=True, timeout=60).stdout
        gray = np.frombuffer(raw, np.uint8)
        score = float(gray.mean() * gray.std()) if raw else -1.0
        if score > level:
            best, level = t, score
    if best is None:
        raise RuntimeError(f"no readable picture in {video.name}")
    subprocess.run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-ss", f"{best:.2f}", "-i", str(video), "-frames:v", "1",
                    "-q:v", "2", str(out)], check=True, timeout=60)
    return out
