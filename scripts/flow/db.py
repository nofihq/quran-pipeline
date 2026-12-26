"""The flow's durable state: one SQLite file under data/flow.

Every step reads its work from here and writes its result back in one
transaction, so a crash, a reboot or a sleeping PC leaves each item in a state
the next run picks up again. Media lives on disk; rows hold paths and hashes.
"""
from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "flow"
DB = DATA / "flow.sqlite3"
CONFIG = ROOT / "config" / "flow.json"               # the defaults everyone gets
LOCAL = ROOT / "config" / "flow.local.json"          # this person's changes only (not in git)

SCHEMA = """
CREATE TABLE IF NOT EXISTS accounts (
  platform TEXT NOT NULL, handle TEXT NOT NULL,
  source TEXT NOT NULL,                 -- following | config
  active INTEGER NOT NULL DEFAULT 1,
  reciter TEXT,                         -- a verified one-reciter account, else NULL
  role TEXT NOT NULL DEFAULT 'probe',   -- probe | recitation | background | other
  added_at REAL NOT NULL, polled_at REAL, backfilled INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (platform, handle));
CREATE TABLE IF NOT EXISTS items (
  item_id TEXT PRIMARY KEY,             -- platform:id
  platform TEXT NOT NULL, handle TEXT NOT NULL, url TEXT NOT NULL,
  posted_at REAL, duration REAL, caption TEXT,
  state TEXT NOT NULL,                  -- listed | downloaded | sorted | skipped | failed
  kind TEXT,                            -- recitation | background | review | none
  reason TEXT, media TEXT, media_sha256 TEXT,
  attempts INTEGER NOT NULL DEFAULT 0, next_try_at REAL NOT NULL DEFAULT 0,
  created_at REAL NOT NULL, updated_at REAL NOT NULL);
CREATE INDEX IF NOT EXISTS items_state ON items(state, next_try_at);
CREATE INDEX IF NOT EXISTS items_account ON items(handle, state);
CREATE TABLE IF NOT EXISTS audio (
  audio_id TEXT PRIMARY KEY,            -- sha256 of the stored audio file
  item_id TEXT NOT NULL, part INTEGER NOT NULL DEFAULT 0,
  path TEXT NOT NULL, job_dir TEXT NOT NULL, duration REAL NOT NULL,
  verses TEXT NOT NULL,                 -- JSON list of "s:a"
  surah INTEGER NOT NULL, ayah_from INTEGER NOT NULL, ayah_to INTEGER NOT NULL,
  reciter TEXT, reciter_source TEXT, reciter_checked INTEGER NOT NULL DEFAULT 0,
  own_picture TEXT,                     -- a clean picture from the same post, if any
  uses INTEGER NOT NULL DEFAULT 0, last_used_at REAL,
  bytes INTEGER NOT NULL, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS backgrounds (
  bg_id TEXT PRIMARY KEY, item_id TEXT NOT NULL, handle TEXT NOT NULL,
  path TEXT NOT NULL, duration REAL NOT NULL, look TEXT NOT NULL,
  loop_end REAL, uses INTEGER NOT NULL DEFAULT 0, last_used_at REAL,
  bytes INTEGER NOT NULL, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS renders (
  render_id TEXT PRIMARY KEY, audio_id TEXT NOT NULL, backgrounds TEXT NOT NULL,
  path TEXT NOT NULL, duration REAL NOT NULL, caption TEXT NOT NULL,
  state TEXT NOT NULL,                  -- draft | ready | posted | failed | expired
  bytes INTEGER NOT NULL, created_at REAL NOT NULL, done_at REAL);
CREATE UNIQUE INDEX IF NOT EXISTS renders_pair ON renders(audio_id, backgrounds);
CREATE TABLE IF NOT EXISTS posts (
  render_id TEXT NOT NULL, platform TEXT NOT NULL,
  state TEXT NOT NULL,                  -- pending | scheduled | posted | failed | unsure (posting.py)
  slot_at REAL, attempts INTEGER NOT NULL DEFAULT 0, posted_at REAL,
  remote_url TEXT, error TEXT,          -- its address once it is public
  PRIMARY KEY (render_id, platform));
CREATE TABLE IF NOT EXISTS review (
  item_id TEXT PRIMARY KEY, path TEXT NOT NULL, reason TEXT NOT NULL,
  bytes INTEGER NOT NULL, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS heard (      -- sound fingerprints, kept when the audio is gone (repost.py)
  key TEXT PRIMARY KEY, item_id TEXT NOT NULL,
  kind TEXT NOT NULL,                   -- recitation | held
  prints BLOB NOT NULL, created_at REAL NOT NULL);
CREATE INDEX IF NOT EXISTS heard_item ON heard(item_id);
CREATE TABLE IF NOT EXISTS paused (     -- TikTok asked for the user: the following list waits (run.py login)
  platform TEXT PRIMARY KEY, reason TEXT NOT NULL, at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS usage (
  month TEXT NOT NULL, provider TEXT NOT NULL, used INTEGER NOT NULL,
  PRIMARY KEY (month, provider));
CREATE TABLE IF NOT EXISTS events (
  at REAL NOT NULL, step TEXT NOT NULL, level TEXT NOT NULL, message TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS events_step ON events(step, level, at);
CREATE INDEX IF NOT EXISTS audio_item ON audio(item_id);
CREATE INDEX IF NOT EXISTS backgrounds_handle ON backgrounds(handle);
"""


def forget_audio(con, audio_id: str) -> None:
    """Delete a library recitation's row. Videos made from it keep what it was, so that a copy of
    it still counts as shown, and one a platform claimed stays known."""
    a = con.execute("SELECT audio_id, item_id, part, verses, reciter, voice, repeat_of FROM audio WHERE audio_id=?", (audio_id,)).fetchone()
    if a:
        con.execute("UPDATE renders SET recital=? WHERE audio_id=?", (json.dumps(dict(a)), audio_id))
        con.execute("DELETE FROM audio WHERE audio_id=?", (audio_id,))


def recitals(con, where: str, args: tuple = ()) -> list[dict]:
    """What the videos selected by `where` (on renders r) recited, newest first."""
    out = []
    for r in con.execute("SELECT r.created_at AS made_at, r.recital, a.audio_id, a.item_id, a.part, a.verses, a.reciter, a.voice, a.repeat_of "
                         f"FROM renders r LEFT JOIN audio a USING(audio_id) WHERE {where} ORDER BY r.created_at DESC", args):
        r = dict(r)
        kept = json.loads(r.pop("recital") or "{}")
        if r["audio_id"] or kept:
            out.append(r if r["audio_id"] else {**r, **kept})
    return out


def config() -> dict:
    """The defaults with this person's own settings on top."""
    base = json.loads(CONFIG.read_text(encoding="utf-8"))
    if not LOCAL.exists():
        return base
    try:
        own = json.loads(LOCAL.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ValueError(f"config/{LOCAL.name} is not valid JSON: {e}") from e
    return _over(base, own)


def _over(base: dict, own: dict) -> dict:
    """Groups are merged setting by setting; a list or a single value is replaced whole."""
    out = dict(base)
    for key, value in own.items():
        out[key] = _over(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def connect(path: Path | None = None) -> sqlite3.Connection:
    path = path or DB
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, timeout=60, isolation_level=None)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA foreign_keys=ON")
    con.executescript(SCHEMA)
    _add_columns(con)
    return con


# Columns added after the first release; added in place so existing data is kept.
ADDED = {
    "renders": {"sha256": "TEXT",        # completed MP4, verified before upload
                "recital": "TEXT"},      # what it recited, once its audio has left the library (forget_audio)
    "audio": {"vibe": "TEXT",            # JSON: CLIP look of the post's original visuals (creator's pairing)
              "own_judged": "INTEGER NOT NULL DEFAULT 0",
              "compose_retry_at": "REAL NOT NULL DEFAULT 0",
              "repeat_of": "TEXT",       # audio_id with the same reciter and verses, which is used instead
              "voice": "TEXT"},          # JSON: voice fingerprint (voice.py); "[]" when it cannot be made
    "backgrounds": {"vibe": "TEXT",      # JSON: CLIP judgement (scenery, mood, embedding)
                    "judged": "INTEGER NOT NULL DEFAULT 0",
                    "width": "INTEGER", "height": "INTEGER"},
    "posts": {"clicked_at": "REAL",      # when the request that can publish was sent; NULL: never
              "remote_id": "TEXT",       # the service's id of the upload while that is open, then of the post
              "sent_bytes": "INTEGER"},  # size of the file that was sent, which can be a copy in another shape
    "accounts": {"uid": "TEXT",          # TikTok's own id: stays when the handle changes or is not reported
                 "missing_at": "REAL",   # first complete following list without this account
                 "short_at": "REAL"},    # first poll whose list stopped before the known posts
    "items": {"cover": "TEXT",           # cover pre-check for background accounts: ok | text | unrelated
              "views": "INTEGER"},       # as last listed
}


def _add_columns(con: sqlite3.Connection) -> None:
    def missing():
        return [(table, name, kind) for table, cols in ADDED.items()
                for have in [{r[1] for r in con.execute(f"PRAGMA table_info({table})")}]
                for name, kind in cols.items() if name not in have]
    if missing():
        with tx(con):                        # looked at again under the lock: two runs may start at once
            for table, name, kind in missing():
                con.execute(f"ALTER TABLE {table} ADD COLUMN {name} {kind}")


@contextmanager
def tx(con: sqlite3.Connection):
    con.execute("BEGIN IMMEDIATE")
    try:
        yield con
        con.execute("COMMIT")
    except BaseException:
        if con.in_transaction:           # SQLite has already rolled back when the disk is full
            con.execute("ROLLBACK")
        raise


def log(con: sqlite3.Connection, step: str, message: str, level: str = "info") -> None:
    con.execute("INSERT INTO events VALUES (?,?,?,?)", (time.time(), step, level, message[:2000]))
    print(f"[{step}] {level}: {message}", flush=True)
