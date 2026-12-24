"""TikTok and Instagram through Buffer's official API (https://developers.buffer.com).

Buffer takes the video file, keeps it, and publishes it at its time, also while this computer is
off. Its free plan holds ten waiting posts per account.
"""
from __future__ import annotations

import base64
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

from remote import NeedsUser, NotNow, Refused, keys, save

API, UPLOADS = "https://api.buffer.com", "https://uploads.buffer.com/uploads"
QUEUE = 10                             # waiting posts per account on the free plan
ONE_REQUEST = 100 * 1024 ** 2          # a larger file would need Buffer's upload in parts
SETTINGS = "https://publish.buffer.com/settings/channels"

CHANNELS = """query($org: OrganizationId!) { channels(input: {organizationId: $org}) {
  id name service serviceId type isDisconnected isLocked isQueuePaused } }"""
CREATE = """mutation($input: CreatePostInput!) { createPost(input: $input) { __typename
  ... on PostActionSuccess { post { id } }
  ... on MutationError { message } } }"""
POST = "query($id: PostId!) { post(input: {id: $id}) { id status externalLink error { message } } }"
RECENT = """query($org: OrganizationId!, $channel: ChannelId!, $since: DateTime!) { posts(first: 50, input: {organizationId: $org,
  filter: {channelIds: [$channel], createdAt: {start: $since}}, sort: [{field: createdAt, direction: desc}]}) {
  edges { node { id text assets { id } } } pageInfo { hasNextPage } } }"""


def _ask(query: str, variables: dict | None = None, key: str | None = None) -> dict:
    head = {"Authorization": f"Bearer {key or keys('buffer')['key']}"}
    r = requests.post(API, json={"query": query, "variables": variables or {}}, headers=head, timeout=60)
    if r.status_code in (401, 403):
        raise NeedsUser("Buffer no longer accepts the key: make a new one and run connect buffer")
    if r.status_code == 429:
        raise NotNow("Buffer's request limit is reached")
    if r.status_code >= 500:
        raise RuntimeError(f"Buffer answered {r.status_code}")
    body = r.json()
    if errors := body.get("errors"):
        codes = {(e.get("extensions") or {}).get("code") for e in errors}
        text = "; ".join(e.get("message", "") for e in errors)[:300]
        if codes & {"UNAUTHENTICATED", "UNAUTHORIZED", "FORBIDDEN"}:
            raise NeedsUser(f"Buffer refused the key: {text}")
        if "NOT_FOUND" in codes:
            raise LookupError(text)
        raise RuntimeError(f"Buffer: {text}")
    return body["data"]


def connect(key: str) -> list[dict]:
    """Check a new key and save it, with the accounts it is for. Without one the saved key is used again.
    Returns the accounts."""
    key = key or keys("buffer")["key"]
    orgs = _ask("{ account { organizations { id } } }", key=key)["account"]["organizations"]
    for org in orgs:
        found = [c for c in _ask(CHANNELS, {"org": org["id"]}, key)["channels"] if c["service"] in ("tiktok", "instagram")]
        if len({c["service"] for c in found}) < len(found):
            raise NeedsUser("Buffer has two accounts of the same site: keep the one to post to, and connect again")
        if found:
            save("buffer", {"key": key, "org": org["id"], "accounts": {c["service"]: {"id": c["serviceId"], "name": c["name"]} for c in found}})
            return found
    raise NeedsUser("no TikTok or Instagram account is connected in Buffer yet")


def channel(platform: str) -> dict:
    """The account that was connected, when it can publish by itself. Another one is never used."""
    k = keys("buffer")
    if platform not in k["accounts"]:
        raise NeedsUser(f"{platform} was not in Buffer yet when it was connected: run connect buffer again")
    c = next((c for c in _ask(CHANNELS, {"org": k["org"]})["channels"]
              if c["service"] == platform and c["serviceId"] == k["accounts"][platform]["id"]), None)
    if not c:
        raise NeedsUser(f"{k['accounts'][platform]['name']} is no longer in Buffer for {platform}: add it there, or run connect buffer again")
    if c["isDisconnected"] or c["isLocked"]:
        raise NeedsUser(f"Buffer has lost its connection to {platform}: refresh it on Buffer's channels page")
    if c["isQueuePaused"]:
        raise NeedsUser(f"the {platform} queue is paused in Buffer")
    if platform == "instagram" and c["type"] == "profile":
        raise NeedsUser("Instagram lets Buffer post by itself only for a Business or Creator account")
    return c


def _upload(video: Path) -> str:
    auth = keys("buffer")
    size = video.stat().st_size
    if size > ONE_REQUEST:
        raise Refused(f"{size / 1024 ** 2:.0f} MB is too large for one upload to Buffer")
    b64 = lambda s: base64.b64encode(s.encode()).decode()  # noqa: E731
    with video.open("rb") as f:
        r = requests.post(UPLOADS, data=f, timeout=(30, 900), headers={
            "Authorization": f"Bearer {auth['key']}", "Tus-Resumable": "1.0.0",
            "Content-Type": "application/offset+octet-stream", "Upload-Length": str(size),
            "Upload-Metadata": f"filename {b64('video.mp4')},organizationId {b64(auth['org'])}"})
    if r.status_code in (401, 403):
        raise NeedsUser("Buffer's key may not upload videos: make one with every permission and run connect buffer")
    if r.status_code in (400, 413, 415, 422):
        raise Refused(f"Buffer did not take the file: {r.status_code} {r.text[:200]}")
    if r.status_code != 201:
        raise NotNow(f"Buffer's upload answered {r.status_code}")
    asset = r.json()
    if asset.get("status") != "ready":
        raise NotNow(f"Buffer's upload is {asset.get('status')}")
    return asset["id"]


def publish(platform: str, video: Path, caption: str, at: datetime | None, cover_ms: int, sending) -> str:
    """Hand the video over for `at`, or for right now. Returns Buffer's id of the post. `sending` is
    called with the id of the uploaded file just before the one request that makes the post: an error after
    it leaves the end open, and that id finds the post."""
    try:
        where, asset = channel(platform), _upload(video)
    except requests.RequestException as e:
        raise NotNow(f"Buffer cannot be reached: {type(e).__name__}") from e
    post = {"text": caption, "channelId": where["id"], "schedulingType": "automatic", "needsApproval": False,
            **({"mode": "customScheduled", "dueAt": at.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")} if at else {"mode": "shareNow"}),
            "assets": [{"video": {"id": asset, "metadata": {"thumbnailOffset": cover_ms}}}],
            "metadata": {"instagram": {"type": "reel", "shouldShareToFeed": True}} if platform == "instagram" else {}}
    sending(asset)
    got = _ask(CREATE, {"input": post})["createPost"]
    kind = got["__typename"]
    if kind == "PostActionSuccess":
        return got["post"]["id"]
    if kind == "LimitReachedError":
        raise NotNow(f"Buffer: {got['message']}")
    if kind == "UnauthorizedError":
        raise NeedsUser(f"Buffer: {got['message']}")
    if kind in ("InvalidInputError", "NotFoundError"):
        raise Refused(f"Buffer: {got['message']}")
    raise RuntimeError(f"Buffer: {got['message']}")          # an error of theirs: it may have been made


def state(post_id: str) -> tuple[str, str]:
    """("scheduled" | "posted" | "failed" | "gone", the video's address or what went wrong)."""
    try:
        p = _ask(POST, {"id": post_id})["post"]
    except LookupError:
        p = None
    if not p:
        return "gone", "it is no longer in Buffer"
    if p["status"] == "sent":
        return "posted", p["externalLink"] or ""
    if p["status"] == "error":
        return "failed", (p["error"] or {}).get("message", "")
    return ("scheduled", "") if p["status"] in ("scheduled", "sending") else ("gone", f"it is now a {p['status']} in Buffer")


def find(platform: str, asset: str, caption: str, since: float, known: set[str]) -> str | None:
    """The post made by a request whose answer never came: the one with the file uploaded for it."""
    start = datetime.fromtimestamp(since, timezone.utc) - timedelta(minutes=10)          # the two clocks may differ
    got = _ask(RECENT, {"org": keys("buffer")["org"], "channel": channel(platform)["id"],
                        "since": start.strftime("%Y-%m-%dT%H:%M:%S.000Z")})["posts"]
    posts = [e["node"] for e in got["edges"]]
    if ours := next((p["id"] for p in posts if any(a["id"] == asset for a in p["assets"])), None):
        return ours
    if got["pageInfo"]["hasNextPage"] or any(p["id"] not in known and p["text"].split() == caption.split() for p in posts):
        raise RuntimeError("Buffer has a new post that may be this one")
    return None
