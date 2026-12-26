"""Sort a downloaded post into what it can give: recitation audio, a background
picture, review material, or nothing.

  engine pass                -> audio into the library (split at ayah ends when long);
                                its own picture too when no text is burned in; text-free
                                frames of the original video, so the judge can read its vibe
  engine "no passage" + clean picture (no burned-in text)  -> background
  engine hold on Quran-like audio -> review/ (source + reasons), for training
  anything else              -> nothing kept

Burned-in text is judged by a language-blind text detector: any lasting text
means the picture is not reusable, whether it is Quran, English or a handle.
The source download is deleted once the item is sorted.
"""
from __future__ import annotations

import json
import shutil
import time
from collections import Counter
from pathlib import Path
from typing import NamedTuple

import db
import engine_call
import intake
import judge
import media
import records
import repost
import screen

LIB = db.DATA / "library"
AUDIO = LIB / "audio"
BACKGROUNDS = LIB / "backgrounds"
PICTURES = LIB / "pictures"
JOBS = db.DATA / "jobs"
REVIEW = records.REVIEW
WORK = db.DATA / "work"
SAME = "same recording as "


def main_passage(cards: list[dict]) -> tuple[int, int, int]:
    """(surah, first ayah, last ayah) a clip is named after: the surah with the most words
    in it. A clip may open on the end of another one (96:19 before 97, 1:7 before 19:1)."""
    words = Counter()
    for c in cards:
        if ":" in c["verseKey"] and c["verseKey"].split(":")[0].isdigit():
            words[c["verseKey"]] += c["lastWord"] - c["firstWord"] + 1
    size = Counter()
    for key, n in words.items():
        size[int(key.split(":")[0])] += n
    surah = size.most_common(1)[0][0]
    ayahs = [int(k.split(":")[1]) for k in words if int(k.split(":")[0]) == surah]
    return surah, min(ayahs), max(ayahs)


def sort_item(con, item: dict, src: Path) -> dict:
    cfg = db.config()
    WORK.mkdir(parents=True, exist_ok=True)
    info = media.probe(src)
    if not info["audio"] and not info["video"]:
        return _done(con, item, "none", "no audio or video stream")
    stem = item["item_id"].replace(":", "-")
    result = twin = None
    if info["audio"]:
        full_audio = media.library_audio(src, WORK / stem, info)
        # Exact library duplicate from another post. A retry of this same
        # post must still finish its frames and any remaining parts.
        digest = media.sha256(full_audio)
        known = con.execute("SELECT path, item_id FROM audio WHERE audio_id=? AND item_id<>?",
                            (digest, item["item_id"])).fetchone()
        if known:
            stored = Path(known[0])
            if stored.is_file() and media.sha256(stored) == digest:
                return _done(con, item, "recitation", f"{SAME}{known[1]}")      # an unfollow brings this one back
            intake.refetch(con, digest, "is damaged")          # and this post takes its place
        prints = repost.fingerprint(full_audio)
        twin = repost.find(con, prints, item["item_id"])
        # A longer cut may recite more: the engine hears it, and the fuller one is used (repost.tag_repeats).
        if twin and twin[1] == "recitation" and cfg["library"]["skip_repeats"] and repost.find(con, prints, item["item_id"], ("recitation",), whole=True):
            return _done(con, item, "recitation", f"{SAME}{twin[0]}")
        result = engine_call.run(full_audio, WORK / f"{stem}-job")
    if result and result["status"] == "pass":
        # Strict detection includes every box kept by the normal detector.
        look = screen.look(src, strict=True) if info["video"] and abs(info["offset"]) <= 0.02 else None
        own = src if cfg["sorting"]["use_own_picture"] and _usable(look, cfg) else None
        kept, problems = _keep_audio(con, item, full_audio, result, own, info, cfg)
        if problems:
            _to_review(con, item, src, {**result, "issues": problems})
            if not kept:
                return _done(con, item, "review", "; ".join(problems)[:400])
        if kept and not problems:          # a clean copy of the held rest must still be heard
            repost.remember(con, item["item_id"], "recitation", prints)
        if info["video"] and kept:
            first = f"a-{kept[0][:16]}"
            judge.keep_frames(src, first)
            for other in kept[1:]:
                shutil.copytree(judge.FRAMES / first, judge.FRAMES / f"a-{other[:16]}", dirs_exist_ok=True)
        detail = f"{len(kept)} audio part(s); picture {'kept' if own else 'not reusable'}" if kept else "duplicate audio"
        if problems:
            detail += "; remaining parts in review"
        return _done(con, item, "recitation", detail)

    account = con.execute("SELECT s.role FROM items i JOIN accounts s USING(platform,handle) WHERE i.item_id=?",
                          (item["item_id"],)).fetchone()
    if result is None or engine_call.no_recitation(result, scenery=bool(account) and account[0] == "background"):
        eligible = info["video"] and info["duration"] >= cfg["sorting"]["background_min_seconds"]
        look = screen.look(src) if eligible else None
        if _usable(look, cfg):
            _keep_background(con, item, src, info, cfg)
            return _done(con, item, "background", "clean picture, no recitation")
        why = "text on screen" if look and look.has_text else "too short or no picture"
        return _done(con, item, "none", f"no recitation; picture not usable ({why})")

    if twin and twin[1] == "held":  # this copy did not pass either: one held copy is enough
        return _done(con, item, "review", f"held; {SAME}{twin[0]}")
    _to_review(con, item, src, result)
    repost.remember(con, item["item_id"], "held", prints)
    return _done(con, item, "review", "; ".join(result["issues"])[:400])


def _usable(look, cfg) -> bool:
    return bool(look and look.frames and not (look.has_text and cfg["sorting"]["refuse_text_on_screen"]))


def _keep_audio(con, item, full_audio: Path, result: dict, picture_src: Path | None, info: dict,
                cfg) -> tuple[list[str], list[str]]:
    """Return saved audio IDs and any unsafely split or held parts."""
    lib = cfg["library"]
    parts = split_points(result["cards"], result["duration"] or info["duration"], lib, result["words"])
    if not parts:
        return [], ["no safe ayah boundaries for a complete split"]
    kept, problems = [], []
    checked = _check_parts(full_audio, result, parts, lib["post_max_seconds"])
    for n, (a, b, piece, piece_job, res, problem) in enumerate(checked):
        if problem:
            problems.append(f"part {n} held: {problem[:200]}")
            db.log(con, "sort", f"{item['item_id']} {problems[-1]}", "warn")
            continue
        audio_id = res["job"]["sha256"]  # engine_call already verified these bytes
        previous = con.execute("SELECT audio_id FROM audio WHERE item_id=? AND part=?",
                               (item["item_id"], n)).fetchone()
        if previous:
            if previous[0] != audio_id:
                raise engine_call.EngineFault("split changed during retry")
            kept.append(audio_id)  # interrupted between library insertion and finalizing the source
            continue
        if con.execute("SELECT 1 FROM audio WHERE audio_id=?", (audio_id,)).fetchone():
            continue
        AUDIO.mkdir(parents=True, exist_ok=True)
        JOBS.mkdir(parents=True, exist_ok=True)
        dst = AUDIO / f"{audio_id[:16]}{piece.suffix}"
        shutil.copyfile(piece, dst)
        job_dir = JOBS / audio_id[:16]
        if job_dir.exists():
            shutil.rmtree(job_dir)
        # The stored copy has the same bytes (same sha256) as the file the engine passed,
        # so its job is kept as is; the renderer checks the hash before every use.
        shutil.copytree(piece_job, job_dir)
        if media.sha256(dst) != json.loads((job_dir / "job.json").read_text(encoding="utf-8"))["sha256"]:
            shutil.rmtree(job_dir)
            dst.unlink(missing_ok=True)
            raise engine_call.EngineFault("library copy differs from approved audio")
        own = None
        if picture_src is not None and info["video"]:
            PICTURES.mkdir(parents=True, exist_ok=True)
            own = PICTURES / f"{audio_id[:16]}.mp4"
            media.picture(picture_src, own, a, b if b is not None else info["duration"], info["video"])
        verses = res["verses"]
        s, first, last = main_passage(res["cards"])
        size = dst.stat().st_size + _dir_bytes(job_dir) + (own.stat().st_size if own else 0)
        with db.tx(con):
            con.execute("INSERT INTO audio(audio_id,item_id,part,path,job_dir,duration,verses,surah,ayah_from,ayah_to,"
                        "own_picture,bytes,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (audio_id, item["item_id"], n, str(dst), str(job_dir), res["duration"],
                         json.dumps(verses), s, first, last, str(own) if own else None, size, time.time()))
        kept.append(audio_id)
    return kept, problems


class _Part(NamedTuple):
    start: float
    end: float | None
    audio: Path
    job: Path
    result: dict
    problem: str | None = None


def _check_parts(full_audio, result, parts, maximum) -> list[_Part]:
    """Verify cuts before storing any parts. A single disputed split may be
    removed if the longer piece still fits and passes with the full sequence."""
    if len(parts) == 1:
        return [_Part(0., None, full_audio, WORK / f"{full_audio.stem}-job", result)]

    def check(first, last):
        a, b = parts[first][0], parts[last][1]
        stem = f"{full_audio.stem}-p{first}-{last}"
        piece, job = WORK / f"{stem}.opus", WORK / f"{stem}-job"
        media.extract_audio(full_audio, piece, a, b)
        res = engine_call.run(piece, job)
        expected = [c for c in result["cards"] if a <= c["speechStart"] < b]
        problem = None
        if not _part_matches(res, expected, first > 0, last + 1 < len(parts)):
            problem = "; ".join(res["issues"]) or "changed word sequence or clipped split edge"
        return _Part(a, b, piece, job, res, problem)

    checked = [check(i, i) for i in range(len(parts))]
    failed = [i for i, entry in enumerate(checked) if entry.problem]
    if len(failed) == 1:
        i = failed[0]
        for left in (i - 1, i):
            if 0 <= left < len(parts) - 1 and parts[left + 1][1] - parts[left][0] <= maximum:
                merged = check(left, left + 1)
                if not merged.problem:
                    checked[left:left + 2] = [merged]
                    break
    return checked


def _sequence(cards):
    return [(c["verseKey"], i) for c in cards for i in range(c["firstWord"], c["lastWord"] + 1)]


def _part_matches(res, expected, split_left, split_right):
    words = res["words"]
    if res["status"] != "pass" or not words or not res["cards"] or not expected:
        return False
    if split_left and (words[0]["word"] != 0 or res["cards"][0].get("partialHead")):
        return False
    if split_right and not res["cards"][-1]["showAyahMarker"]:
        return False
    if any(w.get("cut") or w["coverage"] <= 0.5
           for w, internal in ((words[0], split_left), (words[-1], split_right)) if internal):
        return False
    return _sequence(res["cards"]) == _sequence(expected) == [(w["key"], w["word"]) for w in words]


def split_points(cards: list[dict], duration: float, lib: dict, words=None) -> list[tuple[float, float | None]]:
    """Prefer pauses between complete ayahs. Recheck every resulting piece independently."""
    if duration <= lib["post_max_seconds"]:
        return [(0.0, None)]
    # Presentation deliberately bridges pauses. Cut on the acoustic clock,
    # after the last voiced tail, with headroom on both sides of each cut.
    if words is not None and _sequence(cards) != [(w["key"], w["word"]) for w in words]:
        return []
    pauses, handoffs, short_breaks = [], [], []
    i = 0
    # Keep a restart with its first occurrence, including multi-ayah repeats.
    last = {c["verseKey"]: j for j, c in enumerate(cards)} if words else {}
    through = -1
    for j, (c, nxt) in enumerate(zip(cards, cards[1:])):
        if words:
            i += c["lastWord"] - c["firstWord"] + 1
            left, right = words[i - 1], words[i]
            through = max(through, last[c["verseKey"]])
            if (j < through or right["word"] != 0 or nxt.get("partialHead")
                    or any(w.get("cut") or w.get("coverage", 0) <= 0.5 for w in (left, right))):
                continue
        if not c.get("showAyahMarker") or c.get("partialTail"):
            continue
        end = c.get("speechEnd", c["end"])
        start = nxt.get("speechStart", nxt["start"])
        cut = round((end + start) / 2, 3)
        if start - end >= 0.12:
            pauses.append(cut)
        # Reverb can extend an acoustic tail to the next onset. Only consider
        # a handoff if the aligned words independently show a clear break.
        elif words and left["end"] <= end <= cut <= start <= right["start"]:
            gap = round(right["start"] - left["end"], 3)
            confidence = min(left["confidence"], right["confidence"])
            if gap >= 0.20 and confidence >= 0.85:
                handoffs.append(cut)
            elif gap >= 0.10 and confidence >= 0.98 and left["coverage"] == right["coverage"] == 1:
                short_breaks.append(cut)
    candidates = []
    for tier in (pauses, handoffs, short_breaks):
        if tier:
            candidates.extend(tier)
            plan = _plan(sorted(candidates), duration, lib)
            if plan:
                return plan
    return []


def _plan(cuts, duration, lib):
    # A greedy cut can strand a short final ayah. Find the complete plan
    # closest to the target lengths, or retain the source for review.
    best = {0.0: (0.0, [])}
    for end in [*cuts, duration]:
        choices = [(cost + (end - start - lib["part_target_seconds"]) ** 2, spans + [(start, end)])
                   for start, (cost, spans) in best.items()
                   if lib["part_min_seconds"] <= end - start <= lib["post_max_seconds"]]
        if choices:
            best[end] = min(choices)
    return best.get(duration, (0, []))[1]


def _keep_background(con, item, src: Path, info: dict, cfg) -> None:
    BACKGROUNDS.mkdir(parents=True, exist_ok=True)
    keep = cfg["sorting"]["background_max_keep_seconds"]
    # Skip the first and last moments: fades, intros and end cards sit there.
    a = min(0.5, info["duration"] * 0.05)
    b = min(info["duration"] - min(1.0, info["duration"] * 0.08), a + keep)
    tmp = WORK / f"{item['item_id'].replace(':', '-')}-bg.mp4"
    media.picture(src, tmp, a, b, info["video"])
    bg_id = media.sha256(tmp)[:16]
    dst = BACKGROUNDS / f"{bg_id}.mp4"
    shutil.move(tmp, dst)
    got = media.probe(dst)
    dur = got["duration"]
    look, at = media.look(dst), media.cuts(dst)
    if at:
        look |= {"cuts": at, "shots": media.whole_shots(dst, at, dur)}
    with db.tx(con):
        con.execute("INSERT OR IGNORE INTO backgrounds(bg_id,item_id,handle,path,duration,look,loop_end,bytes,"
                    "created_at,width,height) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                    (bg_id, item["item_id"], item["handle"], str(dst), dur, json.dumps(look),
                     media.loop_point(dst, dur), dst.stat().st_size, time.time(), *got["video"]))


def _to_review(con, item, src: Path, result: dict) -> None:
    why = records.why_held(result["issues"])
    folder = REVIEW / why / item["item_id"].replace(":", "-")
    folder.mkdir(parents=True, exist_ok=True)
    dst = folder / ("source" + src.suffix)
    shutil.copyfile(src, dst)
    reason = {"item": item["item_id"], "url": item["url"], "caption": item.get("caption"),
              "folder": why, "issues": result["issues"], "verses": result["verses"]}
    if run := result.get("job", {}).get("reviewWordRun"):
        reason["reviewWordRun"] = run
        # A poor first reading can name a completely different surah.
        if (result.get("similarity") or 0) < engine_call.NOT_QURAN_SIMILARITY:
            reason["verses"] = []
    (folder / "reason.json").write_text(json.dumps(reason, ensure_ascii=False, indent=1), encoding="utf-8")
    with db.tx(con):
        con.execute("INSERT OR REPLACE INTO review VALUES(?,?,?,?,?)",
                    (item["item_id"], str(folder), "; ".join(result["issues"])[:500], _dir_bytes(folder),
                     time.time()))


def _done(con, item, kind: str, reason: str) -> dict:
    with db.tx(con):
        con.execute("UPDATE items SET state='sorted', kind=?, reason=?, updated_at=? WHERE item_id=?",
                    (kind, reason, time.time(), item["item_id"]))
        db.log(con, "sort", f"{item['item_id']} -> {kind}: {reason}")
    for p in WORK.glob(item["item_id"].replace(":", "-") + "*"):
        shutil.rmtree(p) if p.is_dir() else p.unlink(missing_ok=True)
    return {"kind": kind, "reason": reason}


def _dir_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) if path.exists() else 0
