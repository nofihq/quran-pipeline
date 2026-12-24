#!/usr/bin/env python3
"""Blind listening audit with Google Gemini (development ear, never in production).

Sends each audio file, alone, with a brief to the Gemini API and writes one JSON
line per file. The key is read from GEMINI_API_KEY or ~/.gemini/.env and is never
printed or written. Run it only on the user's own free-tier key.

usage: gemini_listen.py BRIEF OUT.jsonl MODEL FILE...
"""
from __future__ import annotations

import base64
import http.client
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

API = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
MIME = {".mp3": "audio/mpeg", ".wav": "audio/wav", ".m4a": "audio/mp4", ".flac": "audio/flac"}
MAX_BYTES = 15 * 1024 * 1024   # inline request limit is 20 MB after base64


def api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY", "")
    env = Path.home() / ".gemini" / ".env"
    if not key and env.is_file():
        for line in env.read_text().splitlines():
            if line.startswith("GEMINI_API_KEY="):
                key = line.split("=", 1)[1]
    key = key.strip()
    if not key or any(c.isspace() or ord(c) < 33 for c in key):
        raise SystemExit("GEMINI_API_KEY is missing or malformed")
    return key


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Never follow a redirect: urllib would forward the key header to the new host."""
    def redirect_request(self, *args, **kwargs):
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def _redact(text: str, key: str) -> str:
    return text.replace(key, "[key]") if key else text


def _wait(err: urllib.error.HTTPError | None, attempt: int) -> float:
    try:
        wait = float(err.headers.get("Retry-After")) if err is not None else 30.0 * (attempt + 1)
    except (TypeError, ValueError):
        wait = 30.0 * (attempt + 1)
    return min(300.0, max(1.0, wait))


def listen(path: Path, brief: str, model: str, key: str) -> dict:
    data = path.read_bytes()
    if len(data) > MAX_BYTES:
        return {"id": path.stem, "error": "file too large for an inline request"}
    body = {
        "contents": [{"role": "user", "parts": [
            {"text": brief + f"\nFile id: {path.stem}"},
            {"inline_data": {"mime_type": MIME.get(path.suffix.lower(), "audio/mpeg"),
                             "data": base64.b64encode(data).decode()}}]}],
        "generationConfig": {"temperature": 0, "responseMimeType": "application/json"},
    }
    req = urllib.request.Request(API.format(model=model), data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "x-goog-api-key": key})
    out, last = None, "no attempt"
    for attempt in range(4):
        try:
            with _OPENER.open(req, timeout=600) as r:
                out = json.load(r)
            break
        except urllib.error.HTTPError as e:
            msg = _redact(e.read().decode(errors="replace"), key)[:400]
            last = f"HTTP {e.code}: {msg}"
            if e.code in (429, 500, 503) and attempt < 3 and "limit: 0" not in msg:
                time.sleep(_wait(e, attempt))
                continue
            return {"id": path.stem, "error": last}
        except (urllib.error.URLError, OSError, ValueError, http.client.HTTPException) as e:  # resets, timeouts, truncated or bad JSON
            last = _redact(f"{type(e).__name__}: {e}", key)[:300]
            if attempt < 3:
                time.sleep(_wait(None, attempt))
                continue
    if not isinstance(out, dict):
        return {"id": path.stem, "error": last}
    cands = out.get("candidates") or [{}]
    parts = (cands[0].get("content") or {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    try:
        res = json.loads(text)
    except ValueError:
        res = {"raw": _redact(text, key)[:4000]}
    if isinstance(res, list):
        res = res[0] if res else {}
    if not isinstance(res, dict):
        res = {"raw": _redact(str(res), key)[:4000]}
    if not text.strip() or not any(v for k, v in res.items() if not k.startswith("_")):
        res["error"] = "empty answer: " + json.dumps(out.get("promptFeedback") or cands[0].get("finishReason"))[:200]
    res["id"] = path.stem
    res["_model"] = model
    res["_usage"] = out.get("usageMetadata", {})
    return res


def main() -> None:
    if len(sys.argv) < 5:
        raise SystemExit(__doc__)
    brief = Path(sys.argv[1]).read_text()
    out, model, files = Path(sys.argv[2]), sys.argv[3], [Path(f) for f in sys.argv[4:]]
    key = api_key()
    with out.open("a") as f:
        for p in files:
            res = json.loads(_redact(json.dumps(listen(p, brief, model, key), ensure_ascii=False), key))
            f.write(json.dumps(res, ensure_ascii=False) + "\n")
            f.flush()
            print(p.stem, "error: " + res["error"] if "error" in res else "ok", flush=True)


if __name__ == "__main__":
    main()
