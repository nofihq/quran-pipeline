"""Publish a finished video through YouTube Studio's own upload window.

(The free YouTube API is no use here: uploads from an unaudited project stay private.)
The upload is private until the last step, so YouTube's copyright check is read first.
A claim is no strike: its owner only takes the earnings, so a claimed video is published
like any other (the user's choice, 24 December 2026, also for a Short over one minute, which
YouTube hides from viewers for as long as the claim stands). With `skip_claimed` a claimed
video stays a private draft and "claimed" is returned. A dry run also ends as a private draft.
"""
from __future__ import annotations

import re
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import browser
from posting import Limit, NeedsUser, confirm, guard, own_account, sending

UPLOAD = "https://www.youtube.com/upload"
DIALOG = "ytcp-uploads-dialog"
CHECK_SECONDS = 1200


def verdict(text: str) -> str | None:
    """YouTube's own line under the window: None while it is still checking. Words that name neither
    a clean result nor a claim are "unknown"."""
    if not re.search(r"checks? complete", text, re.I):
        return None
    if re.search(r"no issues found", text, re.I):
        return "clear"
    # "Copyright claim found", "Copyright-protected content found"; not "the copyright check failed"
    rest = re.sub(r"checks? complete\w*", "", text, flags=re.I)
    return "claimed" if re.search(r"(claim|copyright)[^.]*\b(found|detected|identified)|claimed content", rest, re.I) \
        and not re.search(r"\bcheck|fail|n.t\b|\bnot?\b|unable|unavailable|error|without", rest, re.I) else "unknown"


@contextmanager
def _limit_told(page):
    """With its daily limit reached YouTube puts a shade over the window, and every step fails (seen 24 December 2026)."""
    try:
        yield
    except Exception:
        if page.locator(DIALOG).get_by_text(re.compile("upload limit reached", re.I)).first.is_visible():
            raise Limit("YouTube's daily upload limit is reached") from None
        raise


def post(video: Path, caption: str, dry_run: bool = True, cover: Path | None = None, made_for_kids: bool = False,
         skip_claimed: bool = False, at: datetime | None = None) -> dict:
    title, _, rest = caption.partition("\n")
    with browser.session(wait=5) as ctx:
        page = ctx.new_page()
        page.goto(UPLOAD, wait_until="domcontentloaded", timeout=90000)
        page.wait_for_timeout(4000)
        guard(page, "youtube", "open")
        own_account(page, "youtube")
        page.locator(f'{DIALOG} input[type="file"], input[type="file"]').first.set_input_files(str(video), timeout=60000)
        with _limit_told(page):
            box = page.locator(f"{DIALOG} #title-textarea #textbox")
            box.wait_for(timeout=180000)
            page.wait_for_timeout(3000)                 # YouTube fills in the file name first
            for field, text in ((box, title[:100]), (page.locator(f"{DIALOG} #description-textarea #textbox"),
                                                     rest.strip())):
                field.click()
                page.keyboard.press("Control+A")
                page.keyboard.press("Delete")
                page.keyboard.insert_text(text)
                page.wait_for_timeout(600)              # no Escape here: it closes the whole window
                if field.inner_text().split() != text.split():
                    raise RuntimeError(f"YouTube did not take the {'title' if field is box else 'description'}")
            picture = page.locator(f'{DIALOG} ytcp-thumbnail-uploader input[type="file"], {DIALOG} #file-loader')
            if cover and picture.count():               # Shorts choose their own frame and show no upload box
                picture.first.set_input_files(str(cover))
                page.wait_for_timeout(2500)
            kids = "VIDEO_MADE_FOR_KIDS_MFK" if made_for_kids else "VIDEO_MADE_FOR_KIDS_NOT_MFK"
            page.locator(f'{DIALOG} tp-yt-paper-radio-button[name="{kids}"]').click(timeout=15000)
        url = _link(page)
        browser.shot(page, "youtube-details")

        deadline, found = time.monotonic() + CHECK_SECONDS, None
        while not found:
            guard(page, "youtube", "checks")
            found = verdict(page.locator(f"{DIALOG} .progress-label").first.inner_text())
            if not found:
                if time.monotonic() > deadline:
                    if skip_claimed:
                        raise RuntimeError(f"YouTube's checks did not finish in {CHECK_SECONDS // 60} minutes; {url} is a private draft")
                    found = "unfinished"                # no result would keep it private, so none is needed
                    break
                page.wait_for_timeout(4000)
        if found == "unknown" and skip_claimed:         # not a claim on record, and not published either
            browser.shot(page, "youtube-checks-unknown")
            _close(page)
            raise NeedsUser(f"YouTube's copyright check says something new; {url} is a private draft")
        if found == "claimed" and skip_claimed:
            shot = browser.shot(page, "youtube-claimed")
            _close(page)
            return {"state": "claimed", "url": url, "screenshot": str(shot)}
        public = page.locator(f'{DIALOG} tp-yt-paper-radio-button[name="PUBLIC"]')
        for _ in range(4):
            if public.count() and public.is_visible():
                break
            page.locator(f"{DIALOG} #next-button").click(timeout=15000)
            page.wait_for_timeout(2000)
        public.wait_for(timeout=15000)
        if at:
            _set_time(page, at)
        if dry_run:
            shot = browser.shot(page, "youtube-ready")
            _close(page)
            return {"state": "dry_run", "checks": found, "url": url, "screenshot": str(shot)}
        if not url:
            raise RuntimeError("YouTube shows no link for the upload, so nothing could confirm it; it is a private draft")
        own_account(page, "youtube", must=True)         # the address names the channel by now; the list is found by it
        if not at:
            public.click()
        page.wait_for_timeout(800)
        done = page.locator(f"{DIALOG} #done-button")
        if at and done.inner_text().strip() != "Schedule":
            raise RuntimeError(f"YouTube's button says {done.inner_text().strip()!r}")
        sending(0, url, at)
        done.click(timeout=15000)
        for _ in range(30):
            page.wait_for_timeout(2000)
            guard(page, "youtube", "publish")
            if page.get_by_text(re.compile(r"(video|short) (published|scheduled)", re.I)).first.is_visible():
                break
        browser.shot(page, "youtube-after-publish")
        return {"state": "scheduled" if at else "posted", "url": url, "screenshot": confirm(ctx, "youtube", caption, 0, url, at=at)}


def _link(page, seconds: int = 120) -> str | None:
    """The upload's own address: only this can confirm the video afterwards. Known by what it is, not by
    where it stands: YouTube renamed that part of the window (seen 24 December 2026)."""
    deadline = time.monotonic() + seconds
    while True:
        for url in page.locator(f"{DIALOG} a").evaluate_all("all => all.map(a => a.href)"):
            if re.match(r"https?://(?:www\.)?(?:youtube\.com/(?:shorts/|watch\?v=)|youtu\.be/)[\w-]{11}(?![\w-])", url):
                return url
        if time.monotonic() > deadline:
            return None
        page.wait_for_timeout(1000)


def _set_time(page, at: datetime) -> None:
    """YouTube's own scheduler: the day and time are read back. `at` is in the computer's time zone."""
    page.locator(f"{DIALOG} #second-container-expand-button").first.click(timeout=15000)
    page.locator(f"{DIALOG} #timezone-select-button").click(timeout=15000)
    page.locator("tp-yt-paper-item:visible").filter(has_text="Local Time").first.click(timeout=15000)
    page.wait_for_timeout(800)
    day = page.locator(f"{DIALOG} #datepicker-trigger")
    day.click(timeout=15000)
    field = page.locator("ytcp-date-picker input").first
    field.fill(f"{at:%b} {at.day}, {at.year}", timeout=15000)
    field.press("Enter")
    page.wait_for_timeout(1000)
    clock, want = page.locator(f"{DIALOG} #time-of-day-container input").first, f"{int(f'{at:%I}')}:{at:%M %p}"
    clock.fill(want, timeout=15000)
    clock.press("Enter")
    page.wait_for_timeout(1000)
    got = f"{day.inner_text().strip()} {clock.input_value().strip()}"
    if " ".join(got.split()) != f"{at:%b} {at.day}, {at.year} {want}":
        raise RuntimeError(f"YouTube did not take the time {at:%d %b %H:%M}: it shows {got}")


def _close(page) -> None:
    """Close the window; YouTube has already saved the upload as a private draft."""
    page.locator(f"{DIALOG} button[aria-label='Save and close']").first.click(timeout=15000)
    page.wait_for_timeout(3000)
