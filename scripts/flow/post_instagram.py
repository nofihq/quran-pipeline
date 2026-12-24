"""Share a finished video as an Instagram reel through instagram.com's own "New post" window.

Instagram has no drafts on the web and Meta Business Suite saves drafts only for Facebook,
so a dry run does everything up to Share and then discards it.
"""
from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

import browser
from posting import Challenge, before_posting, confirm, guard, own_account, sending, write

HOME = "https://www.instagram.com/"


def _next(page, title: str) -> None:
    page.get_by_role("button", name="Next", exact=True).last.click(timeout=15000)
    page.get_by_role("dialog").get_by_text(title, exact=True).first.wait_for(timeout=60000)


def post(video: Path, caption: str, dry_run: bool = True, cover: Path | None = None,
         at: datetime | None = None) -> dict:
    with browser.session(wait=5) as ctx:
        page = ctx.new_page()
        page.goto(HOME, wait_until="domcontentloaded", timeout=90000)
        page.wait_for_timeout(4000)
        guard(page, "instagram", "open")
        if page.locator('input[name="password"]').count():
            raise Challenge("Instagram is signed out in the flow browser")
        own_account(page, "instagram", must=True)
        before = before_posting(ctx, "instagram", caption)
        page.locator('svg[aria-label="Post"], svg[aria-label="New post"]').first.click(timeout=20000)
        files = page.locator('[role="dialog"] input[type="file"]').last
        files.wait_for(state="attached", timeout=20000)
        files.set_input_files(str(video), timeout=60000)
        crop = page.locator('[role="dialog"] svg[aria-label="Select crop" i]').first
        crop.wait_for(timeout=120000)
        note = page.get_by_role("button", name="OK", exact=True)      # "video posts are shared as reels"
        if note.count() and note.first.is_visible():
            note.first.click()
        guard(page, "instagram", "upload")
        crop.click()
        page.get_by_text("Original", exact=True).first.click(timeout=10000)
        _next(page, "Edit")
        if cover:
            with page.expect_file_chooser(timeout=15000) as chooser:
                page.get_by_text("Select from computer", exact=True).last.click()
            chooser.value.set_files(str(cover))
            page.wait_for_timeout(2500)
        browser.shot(page, "instagram-cover")
        _next(page, "New reel")
        box = page.locator('[role="dialog"] [contenteditable="true"]').first
        write(page, box, caption)
        page.keyboard.press("Escape") if page.locator('[role="listbox"]:visible').count() else None
        if at:
            _set_time(page, at)
        guard(page, "instagram", "caption")
        shot = browser.shot(page, "instagram-ready")
        if dry_run:
            return {"state": "dry_run", "screenshot": str(shot)}      # closing the page drops it
        button = page.get_by_role("button", name="Schedule" if at else "Share", exact=True).last
        button.wait_for(timeout=15000)
        sending(before, at=at)
        button.click(timeout=15000)
        # The window says when it is done sending (this page stays open meanwhile); the profile says if it is posted.
        for _ in range(150):
            page.wait_for_timeout(2000)
            guard(page, "instagram", "share")
            if page.get_by_text(re.compile(r"has been (shared|scheduled)|reel shared", re.I)).first.is_visible():
                break
        browser.shot(page, "instagram-after-share")
        return {"state": "scheduled" if at else "posted", "screenshot": confirm(ctx, "instagram", caption, before, at=at)}


def _set_time(page, at: datetime) -> None:
    """Instagram's own scheduler: the day and time are read back. `at` is in the computer's time zone."""
    window = page.locator('[role="dialog"]').filter(has=page.get_by_label("Schedule content", exact=True)).last
    switch = window.get_by_label("Schedule content", exact=True)
    switch.scroll_into_view_if_needed(timeout=15000)
    if switch.get_attribute("aria-checked") != "true":
        switch.click(timeout=15000, force=True)
    shown = window.get_by_text(re.compile(r"^\w{3}, \w{3} \d{1,2}, \d{4}$")).last
    shown.click(timeout=15000)
    month = page.get_by_text(re.compile(r"^[A-Z][a-z]+ \d{4}$")).last
    for _ in range(3):
        if month.inner_text() == f"{at:%B} {at.year}":
            break
        page.get_by_role("button", name="Next month").click(timeout=5000)
        page.wait_for_timeout(600)
    # The grid begins on a Sunday, with the last days of the month before.
    cell = page.get_by_role("gridcell").nth((at.replace(day=1).weekday() + 1) % 7 + at.day - 1)
    if cell.inner_text().strip() != str(at.day) or cell.get_attribute("aria-disabled") == "true":
        raise RuntimeError(f"Instagram does not offer {at:%d %b}")
    cell.click(timeout=10000)
    page.wait_for_timeout(600)
    parts = [window.get_by_role("spinbutton", name=n) for n in ("Hours", "Minutes", "AM PM")]
    for part, keys in zip(parts, (f"{at:%I}", f"{at:%M}", f"{at:%p}"[0])):
        part.click(timeout=10000)
        page.keyboard.type(keys, delay=120)
        page.wait_for_timeout(500)
    got = [parts[0].get_attribute("aria-valuenow"), parts[1].get_attribute("aria-valuenow"), parts[2].get_attribute("aria-valuetext")]
    if shown.inner_text() != f"{at:%a}, {at:%b} {at.day}, {at.year}" or got != [str(int(f"{at:%I}")), str(at.minute), f"{at:%p}"]:
        raise RuntimeError(f"Instagram did not take the time {at:%d %b %H:%M}: it shows {shown.inner_text()} {got}")
