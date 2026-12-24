"""What the posting services (buffer_api.py, youtube_api.py) share: the saved keys and the ways a
request can end.

The keys are in data/flow/keys.json, readable by this user only and never in git. `run.py connect`
writes them; nothing prints them.
"""
from __future__ import annotations

import fcntl
import json
import os

import db

KEYS = db.DATA / "keys.json"


class Refused(RuntimeError):
    """The service said no to this video. Nothing was published."""


class NotNow(RuntimeError):
    """A limit, an outage or no internet, before anything was published. It lifts by itself."""


class NeedsUser(RuntimeError):
    """Only the user can put this right: a key or an account connection no longer works."""


def keys(service: str) -> dict:
    saved = json.loads(KEYS.read_text(encoding="utf-8")) if KEYS.exists() else {}
    if service not in saved:
        raise NeedsUser(f"{service} is not connected yet: run scripts/flow/run.py connect {service}")
    return saved[service]


def save(service: str, value: dict) -> None:
    """Keep a service's key and its accounts: {site: {id, name}}. An account that videos went to before is
    never replaced by another one."""
    KEYS.parent.mkdir(parents=True, exist_ok=True)
    tmp = KEYS.with_suffix(".tmp")
    with KEYS.with_suffix(".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)           # both services may be connected at the same moment
        saved = json.loads(KEYS.read_text(encoding="utf-8")) if KEYS.exists() else {}
        before = saved.get(service, {}).get("accounts", {})
        for site, account in value["accounts"].items():
            if site in before and before[site]["id"] != account["id"]:
                raise NeedsUser(f"{account['name']} is another {site} account than the one videos went to before ({before[site]['name']}). "
                                f"Connect that one; to really change it, first take \"{service}\" out of {KEYS}")
        value = {**value, "accounts": {**before, **value["accounts"]}}
        tmp.unlink(missing_ok=True)
        with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as f:
            json.dump({**saved, service: value}, f, indent=1)
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(KEYS)
