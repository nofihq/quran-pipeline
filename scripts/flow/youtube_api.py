"""YouTube Shorts through Google's own free API (https://developers.google.com/youtube/v3).

A scheduled video is uploaded as private with `publishAt`: YouTube makes it public at that time by
itself. Since 2 November 2026 uploads from a personal, unaudited project may be public.
"""
from __future__ import annotations

import base64
import hashlib
import json
import secrets
import time
import urllib.parse
import webbrowser
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import requests

from remote import NeedsUser, NotNow, Refused, keys, save

AUTH, TOKEN = "https://accounts.google.com/o/oauth2/v2/auth", "https://oauth2.googleapis.com/token"
API, UPLOAD = "https://www.googleapis.com/youtube/v3", "https://www.googleapis.com/upload/youtube/v3/videos"
SCOPES = "https://www.googleapis.com/auth/youtube.upload https://www.googleapis.com/auth/youtube.readonly"
LIMITS = {"quotaExceeded", "dailyLimitExceeded", "rateLimitExceeded", "userRateLimitExceeded", "uploadLimitExceeded",
          "uploadRateLimitExceeded"}
CATEGORY = "22"                        # People & Blogs, YouTube's own default


def connect(client_file: Path | None = None) -> dict:
    """Open Google's consent page and save what it returns. Gives the channel that was connected.
    Without a file the project that was connected before is used again."""
    client = json.loads(client_file.read_text(encoding="utf-8")).get("installed") if client_file else keys("youtube")
    if not client:
        raise NeedsUser("this file is not for a 'Desktop app' client: create one of that type")
    got: dict = {}
    want, verifier = secrets.token_urlsafe(24), secrets.token_urlsafe(64)

    class Back(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            q = dict(urllib.parse.parse_qsl(urllib.parse.urlparse(self.path).query))
            if q.get("state") == want:
                got.update(q)
            self.send_response(200 if "code" in got else 400)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write(b"Done. You can close this tab." if "code" in got else b"Not connected.")

        def log_message(self, *_):     # the address holds the one-time code
            pass

    with HTTPServer(("127.0.0.1", 0), Back) as server:
        back = f"http://127.0.0.1:{server.server_port}"
        challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
        page = f"{AUTH}?" + urllib.parse.urlencode({
            "client_id": client["client_id"], "redirect_uri": back, "response_type": "code", "scope": SCOPES, "state": want,
            "access_type": "offline", "prompt": "select_account consent", "code_challenge": challenge, "code_challenge_method": "S256"})
        print("Allow access on Google's page. If no page opens, open this address:\n" + page, flush=True)
        webbrowser.open(page)
        server.timeout, deadline = 5, time.monotonic() + 900
        while not got and time.monotonic() < deadline:
            server.handle_request()
    if "code" not in got:
        raise NeedsUser(f"Google gave no access ({got.get('error', 'no answer in 15 minutes')})")
    r = requests.post(TOKEN, timeout=60, data={"client_id": client["client_id"], "client_secret": client["client_secret"], "code": got["code"],
                                               "code_verifier": verifier, "grant_type": "authorization_code", "redirect_uri": back})
    body = r.json()
    if not body.get("refresh_token") or set(SCOPES.split()) - set(body.get("scope", "").split()):
        raise NeedsUser("Google did not give all the access: run it again and tick every box")
    mine = requests.get(f"{API}/channels", params={"part": "snippet", "mine": "true"}, timeout=60,
                        headers={"Authorization": f"Bearer {body['access_token']}"}).json().get("items") or []
    if len(mine) != 1:
        raise NeedsUser("this Google account has no YouTube channel, or the YouTube API is not turned on in the project")
    save("youtube", {"client_id": client["client_id"], "client_secret": client["client_secret"],
                     "refresh_token": body["refresh_token"], "accounts": {"youtube": (account := {"id": mine[0]["id"], "name": mine[0]["snippet"]["title"]})}})
    return account


def _token() -> str:
    k = keys("youtube")
    r = requests.post(TOKEN, timeout=60, data={"client_id": k["client_id"], "client_secret": k["client_secret"],
                                               "refresh_token": k["refresh_token"], "grant_type": "refresh_token"})
    if r.status_code in (400, 401):
        raise NeedsUser("Google ended the access to YouTube: run connect youtube again")
    r.raise_for_status()
    return r.json()["access_token"]


def _refused(r) -> Exception:
    """What an answer that is not a success means. Every one of these leaves nothing published."""
    try:
        e = r.json()["error"]
        why, text = {x.get("reason") for x in e.get("errors") or []}, e.get("message", "")
    except (ValueError, KeyError, TypeError, AttributeError):
        why, text = set(), ""
    text = f"YouTube: {r.status_code} {', '.join(sorted(filter(None, why)))} {text[:200]}"
    if why & LIMITS or r.status_code == 429 or r.status_code >= 500:
        return NotNow(text)
    return NeedsUser(text) if r.status_code in (401, 403) else Refused(text)


def publish(platform: str, video: Path, caption: str, at: datetime | None, cover_ms: int, sending,
            made_for_kids: bool = False) -> str:
    """Upload the video, public at `at` or right now. Returns YouTube's id. `sending` is called with the
    upload's address just before the file goes: an error after it is settled by asking that address."""
    title, _, rest = caption.partition("\n")
    clean = lambda s: s.replace("<", "").replace(">", "").strip()  # noqa: E731
    status = {"privacyStatus": "private", "publishAt": at.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")} if at else {"privacyStatus": "public"}
    size = video.stat().st_size
    try:
        head = {"Authorization": f"Bearer {_token()}"}
        r = requests.post(UPLOAD, params={"uploadType": "resumable", "part": "snippet,status"}, timeout=60,
                          headers={**head, "X-Upload-Content-Length": str(size), "X-Upload-Content-Type": "video/mp4"},
                          json={"snippet": {"title": clean(title)[:100], "description": clean(rest), "categoryId": CATEGORY},
                                "status": {**status, "selfDeclaredMadeForKids": made_for_kids}})
    except requests.RequestException as e:
        raise NotNow(f"YouTube cannot be reached: {type(e).__name__}") from e
    if r.status_code != 200 or "Location" not in r.headers:
        raise _refused(r)
    sending(r.headers["Location"])
    with video.open("rb") as f:
        r = requests.put(r.headers["Location"], data=f, headers={**head, "Content-Type": "video/mp4"}, timeout=(30, 900))
    if r.status_code in (200, 201):
        return r.json()["id"]
    if r.status_code >= 500:
        raise RuntimeError(f"YouTube answered {r.status_code} at the end of the upload")
    raise _refused(r)


def state(video_id: str) -> tuple[str, str]:
    """("scheduled" | "posted" | "failed" | "gone", the video's address or what went wrong)."""
    r = requests.get(f"{API}/videos", params={"part": "status", "id": video_id}, timeout=60,
                     headers={"Authorization": f"Bearer {_token()}"})
    if r.status_code == 404:
        return "gone", "it is no longer on the channel"
    if r.status_code != 200:
        raise _refused(r)
    items = r.json().get("items") or []
    if not items:
        return "gone", "it is no longer on the channel"
    s = items[0]["status"]
    if s.get("uploadStatus") in ("failed", "rejected", "deleted"):
        return "failed", f"{s['uploadStatus']}: {s.get('failureReason') or s.get('rejectionReason') or ''}"
    if s["privacyStatus"] == "public" and s.get("uploadStatus") == "processed":
        return "posted", f"https://www.youtube.com/shorts/{video_id}"
    return "scheduled", ""


def blocked(ids: list[str]) -> list[str]:
    """Those of these videos that hardly any country can play, because of a claim on their sound."""
    out = []
    for i in range(0, len(ids), 50):
        r = requests.get(f"{API}/videos", params={"part": "contentDetails", "id": ",".join(ids[i:i + 50])}, timeout=60,
                         headers={"Authorization": f"Bearer {_token()}"})
        if r.status_code != 200:
            raise _refused(r)
        for v in r.json().get("items") or []:
            where = v["contentDetails"].get("regionRestriction") or {}
            if len(where.get("blocked") or []) > 125 or len(where.get("allowed", range(250))) < 125:      # of about 250
                out.append(v["id"])
    return out


def find(upload: str, size: int) -> str | None:
    """What became of an upload whose answer never came: its id, or None when the file did not get there whole."""
    r = requests.put(upload, timeout=60, headers={"Authorization": f"Bearer {_token()}", "Content-Length": "0", "Content-Range": f"bytes */{size}"})
    if r.status_code in (200, 201):
        return r.json()["id"]
    if r.status_code == 308:               # "resume incomplete": the only answer that says so
        return None
    if r.status_code == 429:
        raise NotNow("YouTube's request limit is reached")
    raise RuntimeError(f"YouTube cannot say yet what became of the upload ({r.status_code})")
