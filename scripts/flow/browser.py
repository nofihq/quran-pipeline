"""The flow's own signed-in browser profile (TikTok, Instagram, YouTube).

One Chrome profile under data/browser-profiles/flow holds the sessions. Only one
process may use it at a time (an exclusive lock), because Chrome corrupts a profile
that two instances open. The window is a normal, visible Chrome: TikTok refuses
headless Chrome, and the flow does not disguise automation. To stay off the
user's screen, that ordinary Chrome runs on its own invisible X display (Xvfb,
the system's, or one unpacked into .runtime/xvfb). `login` opens the sign-in
pages on the real screen once so the user can sign in themself.
"""
from __future__ import annotations

import fcntl
import os
import shutil
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROFILE = ROOT / "data" / "browser-profiles" / "flow"
LOCK = ROOT / "data" / "flow" / "browser.lock"
SHOTS = ROOT / "data" / "flow" / "screens"
XVFB = ROOT / ".runtime" / "xvfb" / "root" / "usr" / "bin" / "Xvfb"      # used before the system's
CHROME = ("/opt/google/chrome/chrome", "/usr/bin/google-chrome")


@contextmanager
def invisible_display():
    """An Xvfb display for the duration of a browser session; yields its DISPLAY value."""
    xvfb = str(XVFB) if XVFB.exists() else shutil.which("Xvfb")
    if not xvfb:
        raise FileNotFoundError("Xvfb is not installed: see docs/setup.md")
    for n in range(99, 140):
        if not Path(f"/tmp/.X11-unix/X{n}").exists() and not Path(f"/tmp/.X{n}-lock").exists():
            break
    else:
        raise RuntimeError("no free X display number")
    proc = subprocess.Popen([xvfb, f":{n}", "-screen", "0", "1366x900x24", "-nolisten", "tcp"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(100):
            if Path(f"/tmp/.X11-unix/X{n}").exists():
                break
            if proc.poll() is not None:
                raise RuntimeError(f"Xvfb exited with {proc.returncode}")
            time.sleep(0.05)
        yield f":{n}"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


@contextmanager
def session(headless: bool = False, wait: float = 600.0, visible: bool = False):
    """Yield a persistent Chrome context on the flow profile, holding the profile lock.
    A headed session runs on an invisible display unless `visible` (sign-in only)."""
    from playwright.sync_api import sync_playwright
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(LOCK, os.O_CREAT | os.O_RDWR, 0o600)
    deadline = time.monotonic() + wait
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            if time.monotonic() > deadline:
                os.close(fd)
                raise TimeoutError("the flow browser profile is busy")
            time.sleep(2)
    try:
        with (invisible_display() if not headless and not visible else _real_display()) as display, \
                sync_playwright() as p:
            env = dict(os.environ)
            if display:
                env["DISPLAY"] = display
            if not visible:      # no sound device at all: upload previews play by themselves
                env.update(PULSE_SERVER="unix:/nonexistent", ALSA_CONFIG_PATH="/dev/null")
            ctx = p.chromium.launch_persistent_context(
                str(PROFILE), channel="chrome", headless=headless, env=env,
                args=["--mute-audio"],
                viewport={"width": 1366, "height": 900}, locale="en-US")
            try:
                yield ctx
            except Exception:                  # what stood in the way is seen only now
                if ctx.pages:
                    shot(ctx.pages[-1], "failed")
                raise
            finally:
                ctx.close()
    finally:
        os.close(fd)


@contextmanager
def _real_display():
    yield None


def signed_in(platform: str | None = None) -> dict:
    """Which platforms the profile holds a session cookie for (names only, never values)."""
    marks = {"tiktok": ("tiktok.com", "sessionid"), "instagram": ("instagram.com", "sessionid"),
             "youtube": ("youtube.com", "LOGIN_INFO")}
    if platform:
        marks = {platform: marks[platform]}
    with session(headless=True, wait=5) as ctx:  # no navigation
        cookies = ctx.cookies([f"https://www.{domain}/" for domain, _ in marks.values()])
    now = time.time()
    out = {}
    for name, (domain, key) in marks.items():
        out[name] = any(c["name"] == key and c["domain"].lstrip(".") in (domain, "www." + domain)
                        and (c.get("expires", -1) in (-1, 0) or c["expires"] > now) for c in cookies)
    return out


def shot(page, label: str) -> Path:
    path = SHOTS / f"{time.strftime('%Y%m%d-%H%M%S')}-{label}.png"
    try:
        SHOTS.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(path), full_page=False, timeout=10000)
    except Exception:  # noqa: BLE001 - a screenshot is evidence only
        pass
    return path


LOGIN_URLS = {
    "tiktok": "https://www.tiktok.com/login",
    "instagram": "https://www.instagram.com/",
    "youtube": "https://accounts.google.com/ServiceLogin?service=youtube&continue=https://studio.youtube.com",
}


def login(platform: str | None = None, wait: float = 0) -> None:
    """Open the flow profile in a plain Chrome on the user's screen so they can sign in.

    Plain on purpose: a Chrome started by Playwright carries automation switches, and
    Google and Instagram refuse sign-ins from it (endless CAPTCHAs, "this browser may
    not be secure"). Nothing drives this window; the user signs in like in any Chrome,
    and the sessions it saves are what the flow uses afterwards. The profile lock is
    held until the window is closed, so the flow never opens the profile at the same time."""
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(LOCK, os.O_CREAT | os.O_RDWR, 0o600)
    deadline = time.monotonic() + wait            # a post in progress ends first
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            if time.monotonic() >= deadline:
                os.close(fd)
                raise TimeoutError("the flow profile is busy. Use its open login window or close it before retrying")
            time.sleep(1)
    try:
        chrome = next((c for c in CHROME if Path(c).exists()), None)
        if not chrome:
            raise FileNotFoundError("Google Chrome is not installed: see docs/setup.md")
        print("Sign in on each tab, then close the Chrome window.", flush=True)
        # basic password store: the same cookie key the flow's Playwright Chrome uses, so both read the sessions
        urls = [LOGIN_URLS[platform]] if platform else list(LOGIN_URLS.values())
        subprocess.run([chrome, f"--user-data-dir={PROFILE}", "--password-store=basic", "--no-first-run",
                        "--new-window", *urls], check=True)
    finally:
        os.close(fd)
