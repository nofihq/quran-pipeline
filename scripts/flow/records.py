"""Readable records: why a recitation was held (its folder in review/), what the library
holds (library/index.csv), and taking back a video whose subtitles turned out wrong."""
from __future__ import annotations

import csv
import json
import shutil
import time
from pathlib import Path

import db

REVIEW = db.ROOT / "review"
WRONG = "wrong-result"
# The first match names the folder. Only Quran is kept here: a clip in which the engine finds
# no recitation never reaches review/.
FOLDERS = (("cannot-split", ("no safe ayah boundaries", "split edge")),
           ("missed-repeat", ("repeat may be hidden", "restart into")),
           ("other-speech", ("speech that is not Quran", "unexplained speech")),
           ("unclear-audio", ("not proven by the audio", "barely heard", "coverage", "uncertain", "skipped with no sign")),
           ("missed-repeat", ("missed repeat",)))


def why_held(issues: list[str]) -> str:
    text = " ".join(issues)
    return next((folder for folder, signs in FOLDERS if any(s in text for s in signs)), "other")


def title(a) -> str:
    import reciter
    span = f"{a['surah']}:{a['ayah_from']}" + (f"-{a['ayah_to']}" if a["ayah_to"] != a["ayah_from"] else "")
    return f"{reciter.surah_names().get(a['surah'], 'Surah')} {span}"


def write_index(con) -> int:
    """library/index.csv: every stored recitation by surah, with its file, reciter and source."""
    rows = con.execute("SELECT a.*, i.url, i.handle, i.views FROM audio a JOIN items i USING(item_id) "
                       "ORDER BY a.surah, a.ayah_from, a.ayah_to, a.repeat_of IS NOT NULL, a.reciter").fetchall()
    names = {r["audio_id"]: Path(r["path"]).name for r in rows}
    index = db.DATA / "library" / "index.csv"
    index.parent.mkdir(parents=True, exist_ok=True)
    tmp = index.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        out = csv.writer(f)
        out.writerow(["recitation", "reciter", "seconds", "file", "repeat of file", "times used", "account", "views", "source"])
        for r in rows:
            out.writerow([title(r), r["reciter"] or "", round(r["duration"]), names[r["audio_id"]],
                          names.get(r["repeat_of"], ""), r["uses"], r["handle"], r["views"] or "", r["url"]])
    tmp.replace(index)
    return len(rows)


def flag(con, video: str, note: str) -> Path:
    """Take back a video with wrong subtitles: its audio and engine job move to
    review/wrong-result/ with `note`, and it is never made or posted again."""
    key = Path(video).stem
    row = con.execute("SELECT audio_id FROM renders WHERE render_id=?", (key,)).fetchone()
    audio = con.execute("SELECT a.*, i.url, i.caption FROM audio a JOIN items i USING(item_id) WHERE a.audio_id LIKE ?",
                        ((row["audio_id"] if row else key) + "%",)).fetchall()
    if len(audio) != 1:
        raise ValueError(f"{video!r} matches {len(audio)} recitations; give the video's file name")
    a = audio[0]
    folder = REVIEW / WRONG / f"{a['item_id'].replace(':', '-')}-{a['part']}"
    held = con.execute("SELECT path FROM review WHERE item_id=?", (a["item_id"],)).fetchone()
    shutil.copytree(a["job_dir"], folder, dirs_exist_ok=True)
    if held and Path(held["path"]) != folder and Path(held["path"]).is_dir():
        shutil.move(held["path"], folder / "held")       # its other parts were held: one folder for the post
    shutil.copy2(a["path"], folder)
    (folder / "reason.json").write_text(json.dumps(
        {"item": a["item_id"], "url": a["url"], "caption": a["caption"], "folder": WRONG, "issues": [note],
         "verses": json.loads(a["verses"]), "reciter": a["reciter"]}, ensure_ascii=False, indent=1), encoding="utf-8")
    videos = con.execute("SELECT render_id, path FROM renders WHERE audio_id=? AND state IN ('ready','draft')",
                         (a["audio_id"],)).fetchall()
    size = sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())
    with db.tx(con):
        con.execute("INSERT OR REPLACE INTO review VALUES(?,?,?,?,?)",
                    (a["item_id"], str(folder), f"{WRONG}: {note}"[:500], size, time.time()))
        for v in videos:
            con.execute("UPDATE renders SET state='failed', bytes=0 WHERE render_id=?", (v["render_id"],))
        db.forget_audio(con, a["audio_id"])
        db.log(con, "flag", f"{title(a)} taken back: {note}")
    for p in con.execute("SELECT p.platform, p.state FROM posts p JOIN renders r USING(render_id) WHERE r.audio_id=? "
                         "AND p.state IN ('scheduled','posted')", (a["audio_id"],)):
        print(f"{p['platform']} already has this video ({p['state']}): delete it there")
    for v in videos:
        Path(v["path"]).unlink(missing_ok=True)
    Path(a["path"]).unlink(missing_ok=True)
    if a["own_picture"]:
        Path(a["own_picture"]).unlink(missing_ok=True)
    shutil.rmtree(a["job_dir"], ignore_errors=True)
    return folder
