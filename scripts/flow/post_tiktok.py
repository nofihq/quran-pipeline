"""Post a finished video to TikTok through the flow's signed-in Chrome (TikTok Studio).

The script fills the same upload page a person uses. It never solves a CAPTCHA
or a verification step: when one appears, it stops, saves a screenshot and
returns "needs_user", and the post waits for the user. `dry_run` does everything
except the final Post click and then discards the upload.
"""
from __future__ import annotations

import re
import time
from datetime import datetime
from pathlib import Path

import browser
from posting import Challenge, before_posting, confirm, guard, in_time, own_account, sending, write

UPLOAD = "https://www.tiktok.com/tiktokstudio/upload?from=webapp"


def _guard(page, label: str) -> None:
    guard(page, "tiktok", label)


def _dismiss(page) -> None:
    """Close TikTok's one-off pop-ups without changing any setting: an offer to turn on
    automatic content checks is answered Cancel, tips are answered Got it."""
    for prompt, button in (("Turn on automatic content checks", "Cancel"), (None, "Got it")):
        try:
            if prompt and not page.get_by_text(prompt).first.is_visible(timeout=300):
                continue
            btn = page.get_by_role("button", name=button, exact=True).last
            if btn.is_visible(timeout=300):
                btn.click(timeout=3000)
                page.wait_for_timeout(600)
        except Exception:  # noqa: BLE001 - nothing to dismiss
            pass


def post(video: Path, caption: str, dry_run: bool = True, visibility: str = "everyone",
         cover: Path | None = None, at: datetime | None = None) -> dict:
    with browser.session(wait=5) as ctx:
        page = ctx.new_page()
        page.goto(UPLOAD, wait_until="domcontentloaded", timeout=90000)
        page.wait_for_timeout(4000)
        _guard(page, "open")
        if "login" in page.url:
            raise Challenge("TikTok is signed out in the flow browser")
        own_account(page, "tiktok", must=True)
        before = before_posting(ctx, "tiktok", caption)
        page.locator('input[type="file"]').first.set_input_files(str(video), timeout=60000)
        # Upload finished: the caption editor is filled with the file name and the Post button enables.
        editor = page.locator('div[contenteditable="true"]').first
        editor.wait_for(timeout=180000)
        post_btn = page.locator('button[data-e2e="post_video_button"]').first
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline:
            _guard(page, "upload")
            _dismiss(page)
            if post_btn.is_visible() and post_btn.is_enabled() and \
                    page.locator("text=/Uploaded/i").first.is_visible(timeout=500):
                break
            page.wait_for_timeout(2000)
        else:
            browser.shot(page, "tiktok-upload-timeout")
            raise RuntimeError("the upload did not finish in 10 minutes")
        _dismiss(page)
        if cover:
            _set_cover(page, cover)
        _set_visibility(page, visibility)
        if at:
            _set_time(page, at)
        write(page, editor, caption, escape=True)         # last, so nothing on the page changes it after
        _guard(page, "caption")
        shot = browser.shot(page, "tiktok-ready")
        if dry_run:
            _discard(page)
            return {"state": "dry_run", "screenshot": str(shot)}
        # The caller has recorded a pending attempt. A lost reply must
        # not authorize another upload at a later slot.
        if post_btn.inner_text().strip() != ("Schedule" if at else "Post"):
            raise RuntimeError(f"TikTok's button says {post_btn.inner_text().strip()!r}")
        sending(before, at=at)
        post_btn.click()
        # TikTok then leaves the upload page. That only says when to look; the list says if it is posted.
        asked = False
        for _ in range(30):
            page.wait_for_timeout(2000)
            _guard(page, "post")
            asked = asked or _still_checking(page, r"Schedule( now| anyway)?" if at else "Post now", at)
            if "/tiktokstudio/upload" not in page.url:
                break
        browser.shot(page, "tiktok-after-post")
        return {"state": "scheduled" if at else "posted", "screenshot": confirm(ctx, "tiktok", caption, before, at=at)}


def _still_checking(page, answer: str, at: datetime | None = None) -> bool:
    """TikTok may ask once more when its own check of the video is not finished. Yes to that, and to
    nothing else: a window that names a problem waits for the user."""
    window = page.locator('[role="dialog"]:visible').last
    if not window.count():
        return False
    text = window.inner_text()
    if not re.search(r"\bcheck", text, re.I) or not re.search(r"still|not (?:yet )?(?:finished|complete)|incomplete|in progress|hasn.t|isn.t", text, re.I) \
            or re.search(r"violat|restrict|copyright|found|detected|ineligible|removed|muted", text, re.I):
        return False
    button = window.get_by_role("button", name=re.compile(f"^{answer}$"))
    if button.count() != 1:
        return False
    in_time(at)                      # the computer may have slept since the first click
    button.click(timeout=5000)
    return True


def _set_cover(page, cover: Path) -> None:
    """TikTok would take the first frame, which is black."""
    page.get_by_text("Edit cover", exact=True).first.click(timeout=15000)
    page.get_by_text("Upload cover", exact=True).first.wait_for(timeout=15000)
    page.locator('input[type="file"][accept*="image"]').last.set_input_files(str(cover))
    page.wait_for_timeout(3000)
    browser.shot(page, "tiktok-cover")
    page.get_by_role("button", name="Save", exact=True).last.click(timeout=15000)
    page.get_by_text("Preview in profile").first.wait_for(state="hidden", timeout=60000)
    page.wait_for_timeout(1000)


def _set_time(page, at: datetime) -> None:
    """TikTok's own scheduler: the day and time are read back. `at` is in the computer's time zone,
    which is what the page calls Local Time. The first time, TikTok asks to keep the video until then."""
    page.get_by_text("Schedule", exact=True).first.click(timeout=15000)
    day, clock = page.get_by_role("combobox", name="Select date"), page.get_by_role("combobox", name="Select time")
    allow = page.get_by_role("button", name="Allow", exact=True)
    for _ in range(20):
        if day.count():
            break
        if allow.count() and page.get_by_text("saved for scheduled posting").first.is_visible():
            allow.last.click(timeout=5000)
        page.wait_for_timeout(500)
    day.click(timeout=15000)
    title = page.locator(".DatePicker__title")
    for _ in range(3):
        if title.inner_text().split() == [f"{at:%B}", f"{at.year}"]:
            break
        page.get_by_role("button", name="Next month").click(timeout=5000)
        page.wait_for_timeout(600)
    page.get_by_role("button", name=re.compile(rf"^\w+, {at:%B} {at.day}\w\w, {at.year}$")).click(timeout=10000)
    page.wait_for_timeout(600)
    if clock.get_attribute("aria-expanded") != "true":
        clock.click(timeout=15000)
    for name in (f"Hours {at:%H}", f"Minutes {at:%M}"):
        page.get_by_role("option", name=name, exact=True).click(timeout=10000)
        page.wait_for_timeout(600)
    page.keyboard.press("Escape")
    page.wait_for_timeout(600)
    got = f"{day.inner_text().strip()} {clock.inner_text().strip()}"
    if got != f"{at:%b} {at.day}, {at.year} {at:%H:%M}" or "Local Time" not in page.locator(".timezone-select input").input_value():
        raise RuntimeError(f"TikTok did not take the time {at:%d %b %H:%M}: it shows {got}")


def _set_visibility(page, visibility: str) -> None:
    """TikTok can remember another audience from an earlier post: read it, and set it if needed."""
    label = {"everyone": "Everyone", "only_me": "Only you", "friends": "Friends"}[visibility]
    box = page.locator('[data-e2e="video_visibility_container"]').first
    if not box.count():                               # the page changed: the audience cannot be read
        raise RuntimeError("TikTok shows no audience setting")
    box.scroll_into_view_if_needed(timeout=15000)
    if label not in box.inner_text():
        box.locator("button").first.click(timeout=15000)
        page.get_by_role("option", name=label).first.click(timeout=15000)
        page.wait_for_timeout(1000)
        if label not in box.inner_text():
            raise RuntimeError(f"TikTok did not take the audience '{label}'")


def _discard(page) -> None:
    try:
        page.locator('button[data-e2e="discard_post_button"]').first.click(timeout=5000)
        page.wait_for_timeout(1000)
        page.locator('button:has-text("Discard")').last.click(timeout=5000)
        page.wait_for_timeout(1500)
    except Exception:  # noqa: BLE001 - leaving the page also drops an unposted upload
        pass
