"""Pair library audio with a picture and render a finished video.

The picture decides the frame: portrait pictures give 1080x1920, landscape ones
1920x1080. Subtitles take the same share of the frame's width in both and stay
centred: a phone shows either as wide as its screen, so the words are equally large.

Which picture: every recitation carries the look of the video its creator first
paired it with (judge.py; text painted out). When it has none, the same
reciter's other videos stand in, then the same account's. Backgrounds are
ranked by how close their look is (CLIP image similarity), so a recitation first
posted over night waves gets night waves again, not a flower field.

Then, in order:
1. the post's own clean picture (no burned-in text), once;
2. the best-matching background at least as long as the audio;
3. that background looped on itself: the loop point is where the clip comes back
   closest to its first frame, and the seam is a 1 s dissolve;
4. backgrounds joined by 1 s dissolves, only when they look alike: same frame
   shape, CLIP similarity >= JOIN_SIM (JOIN_SIM_SAME for one creator's clips) and
   a colour grade close enough to correct; each joined clip is colour-matched to
   the first (brightness, contrast, saturation, warmth), the same account first.
A clip that changes its picture by itself (a photo montage) is never joined with another
and never dissolves: it plays alone, and repeats with a straight cut like its own.
The plan with the fewest repeats wins: a loop plays at most MAX_LOOPS times, and a
chain of 3+ joined clips may play twice through.
A pairing of audio and background is rendered at most once, ever.
Subtitles come from the audio's own engine job, which passed; the render checks
streams, size and duration like scripts/v2/render.py.
"""
from __future__ import annotations

import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

import db
import intake
import media
import repost
import reciter
import stock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import video_edges  # noqa: E402
from video_edges import FPS  # noqa: E402

ROOT = db.ROOT
FONTS = ROOT / "assets" / "fonts" / "ttf"
STYLE = Path(os.environ.get("QP_SUBTITLE_STYLE", ROOT / "config" / "subtitle_style_v2.json"))    # as the engine
OUT = db.DATA / "ready"
FADE = 1.0
JOIN_SIM = 0.88       # CLIP similarity at or above which two clips may be joined (same-scene pairs: 0.88-0.98,
                      # waves against flowers: 0.66-0.82, measured on followed creators' clips 2026-12-20)
JOIN_SIM_SAME = 0.85  # one creator's clips share an edit style; same-account pairs measured 0.62-0.98
SAME_SCENE = 0.985
JOIN_GRADE = 2.5      # media.grade_distance up to which a clip's grade is corrected to its neighbour's
# How well a background must fit (plan_picture's score), and how many days it must have rested
# (None: library.background_cooldown_days). Each step is tried on every recitation before the
# next, so one without a good match waits, yet no posting time stays empty. Unrelated clips
# average 0.69 before colour is counted.
STEPS = ((0.65, None), (0.58, None), (0.58, 4), (-1.0, 4))
MAX_LOOPS = 3         # a looped clip is seen at most this many times
# The picture stays as its creator graded it (the user's choice, 22 December 2026). Only
# right behind the words are highlights softened, by config look.word_shade: 0 leaves them,
# 0.25 is light, 0.5 keeps white text easy to read on snow.
SHADE = "lutyuv=y='val-{:.2f}*max(0,val-106)'"


def _escape(path: Path) -> str:
    return str(path).replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")


def pick_audios(con, cfg) -> list[dict]:
    """Audio that may be used now: least used first, then what the latest videos were not
    (another post, another reciter), then newest, a post's parts in their own order."""
    now = time.time()
    cool = now - cfg["library"]["audio_cooldown_days"] * 86400
    # Optional comment lookups never block an otherwise eligible audio.
    rows = con.execute("SELECT a.* FROM audio a JOIN items i USING(item_id) "
                       "JOIN accounts s ON s.platform=i.platform AND s.handle=i.handle "
                       "WHERE s.active=1 AND i.state='sorted' AND a.repeat_of IS NULL AND a.duration<=? AND a.compose_retry_at<=? AND (a.last_used_at IS NULL OR a.last_used_at<?) "
                       "AND a.audio_id NOT IN (SELECT audio_id FROM renders WHERE state IN ('ready','draft')) "
                       "ORDER BY a.created_at DESC", (cfg["intake"]["max_seconds"], now, cool)).fetchall()
    made = db.recitals(con, "r.state<>'failed'")
    # Shown or still to be shown: posting counts the rest from that day, which can be a week after the making.
    shown = db.recitals(con, "r.render_id IN (SELECT render_id FROM posts WHERE state IN ('posted','unsure','scheduled','pending') AND COALESCE(posted_at,slot_at)>=?)", (cool,))
    out, newest = [], {}
    for a in map(dict, rows):
        newest.setdefault(a["item_id"], a["created_at"])
        # Followed accounts repost each other: any copy that was used counts as this one.
        copies = [m for m in made if same_recitation(a, m)]
        if copies and copies[0]["made_at"] >= cool or any(same_recitation(a, s) for s in shown):
            continue
        out.append({**a, "uses": max(a["uses"], len(copies))})
    latest = made[:cfg["buffer_ready_posts"]]
    posts, reciters = {r["item_id"] for r in latest}, {r["reciter"] for r in latest[:2]} - {None}
    return sorted(out, key=lambda a: (-a["reciter_checked"], a["uses"], a["item_id"] in posts,
                                      a["reciter"] in reciters, -newest[a["item_id"]], a["item_id"], a["part"]))


def same_recitation(a: dict, b: dict) -> bool:
    """The same reciter in the same passage: a repost, or too alike to show again soon."""
    if (a["repeat_of"] or a["audio_id"]) == (b["repeat_of"] or b["audio_id"]):       # also known by the recording itself
        return True
    x, y = set(json.loads(a["verses"])), set(json.loads(b["verses"]))
    if not x or not y or len(x & y) < 0.5 * min(len(x), len(y)):
        return False
    return repost.same_reciter(a, b)


def last_title(audio: dict) -> float:
    path = Path(audio["job_dir"]) / "alignment.json"
    return max((c["end"] for c in json.loads(path.read_text(encoding="utf-8"))["cards"]), default=0.0) if path.is_file() else 0.0


def playable(path: str, duration: float, last_title: float = 0.0) -> float:
    """The length without dead air at the end: a second after the last sound (and the last title),
    if more than two are silent."""
    level = media.loudness_seconds(Path(path))
    heard = np.flatnonzero(level > -60)
    end = max((int(heard[-1]) + 2.0) if len(heard) else duration, last_title + 1.0)
    return end if duration - end > 1 else duration


@lru_cache(maxsize=1024)
def _embedding(vibe_json: str) -> np.ndarray:
    """A background is compared with many neighbours during each plan."""
    value = np.asarray(json.loads(vibe_json)["embedding"], dtype=np.float64)
    value.setflags(write=False)
    return value


@lru_cache(maxsize=1024)
def _look(look_json: str) -> dict:
    return json.loads(look_json)


def _vec(vibe_json: str | None) -> np.ndarray | None:
    if not vibe_json:
        return None
    return _embedding(vibe_json).astype(np.float32)


def colour_gap(a: dict | None, b: dict | None) -> float:
    """What a picture loses for another brightness or warmth than the recitation's own video, on
    the scale of CLIP similarity: night against day costs 0.15. CLIP alone sees what is shown, so
    a dark post with nothing but text got sunny roads and flowers."""
    if not a or not b:
        return 0.0
    return (0.15 * min(1.0, abs(a["brightness"] - b["brightness"]) / 100)
            + 0.05 * min(1.0, abs(a["warmth"] - b["warmth"]) / 60))


def target_grade(audio: dict) -> dict | None:
    return _look(audio["vibe"]).get("grade") if audio.get("vibe") else None


def target_look(con, audio: dict) -> tuple[np.ndarray | None, str]:
    """The look a recitation should get: its original video's, else its reciter's, else its account's."""
    own = _vec(audio.get("vibe"))
    if own is not None:
        return own, "its original video"
    handle = con.execute("SELECT handle FROM items WHERE item_id=?", (audio["item_id"],)).fetchone()["handle"]
    for label, sql, arg in (("reciter", "SELECT vibe FROM audio WHERE reciter=?", audio.get("reciter")),
                            ("account", "SELECT a.vibe FROM audio a JOIN items i USING(item_id) WHERE i.handle=?",
                             handle)):
        if not arg:
            continue
        vecs = [v for v in (_vec(r["vibe"]) for r in con.execute(sql, (arg,))) if v is not None]
        if vecs:
            m = np.mean(vecs, axis=0)
            return m / np.linalg.norm(m), f"the {label}'s other videos ({len(vecs)})"
    return None, "no reference look"


def joinable(a: dict, b: dict) -> bool:
    if _look(a["look"]).get("cuts") or _look(b["look"]).get("cuts"):
        return False
    if (a["width"] > a["height"]) != (b["width"] > b["height"]):
        return False
    sim = float(np.dot(_embedding(a["vibe"]), _embedding(b["vibe"])))
    need = JOIN_SIM_SAME if a.get("handle") and a.get("handle") == b.get("handle") else JOIN_SIM
    return sim >= need and media.grade_distance(_look(a["look"]), _look(b["look"])) <= JOIN_GRADE


def same_scene(a: dict, b: dict) -> bool:
    """The same clip posted twice (re-encoded, so its file differs)."""
    return abs(a["duration"] - b["duration"]) < 0.2 and float(np.dot(_embedding(a["vibe"]), _embedding(b["vibe"]))) > SAME_SCENE


def _usable_look(vibe_json: str | None) -> bool:
    try:
        v = _vec(vibe_json)
        return v is not None and v.ndim == 1 and abs(float(np.linalg.norm(v)) - 1) < 0.01
    except (ValueError, KeyError, TypeError):
        return False


def grade_filter(src: dict, target: dict) -> str:
    """ffmpeg filters moving a clip's colour grade (media.look()["grade"]) toward `target`'s:
    brightness, contrast and saturation with eq, warmth by shifting red against blue."""
    if not src or not target:
        return "null"
    c = min(max(target["contrast"] / max(src["contrast"], 1.0), 0.7), 1.4)
    # eq: out = (in - 0.5) * contrast + 0.5 + brightness (0-1 scale)
    b = (target["brightness"] - ((src["brightness"] - 127.5) * c + 127.5)) / 255.0
    b = min(max(b, -0.2), 0.2)
    sat = min(max(target["saturation"] / max(src["saturation"], 1.0), 0.6), 1.8)
    w = min(max((target["warmth"] - src["warmth"]) / 255.0, -0.2), 0.2)
    return (f"eq=contrast={c:.3f}:brightness={b:.3f}:saturation={sat:.3f},"
            f"colorbalance=rm={w:.3f}:bm={-w:.3f}")


def grade_match(path: str, src: dict, target: dict, work: Path) -> str:
    """grade_filter refined once: the first correction is measured on a small 3 s preview
    and the remaining difference corrected by a second filter (saturation and warmth
    respond less than linearly)."""
    first = grade_filter(src, target)
    if first == "null":
        return first
    probe = work / f"grade-{abs(hash(path)) % 10**8}.mp4"
    media.run(["-t", "3", "-i", path, "-vf", f"{first},scale=-2:270", "-an", "-c:v", "libx264", "-crf", "23",
               "-preset", "veryfast", str(probe)])
    after = media.look(probe).get("grade")
    probe.unlink(missing_ok=True)
    return f"{first},{grade_filter(after, target)}" if after else first


def look_for_cuts(con) -> None:
    """Backgrounds stored before montages were told apart (26 December 2026) are looked at once."""
    for b in con.execute("SELECT bg_id, path, look FROM backgrounds WHERE CASE WHEN json_valid(look) THEN json_extract(look,'$.cuts') IS NULL ELSE 0 END").fetchall():
        try:
            found = media.cuts(Path(b["path"]))
        except (OSError, subprocess.SubprocessError):
            continue                                # damaged: drop_damaged deals with it once it is chosen
        with db.tx(con):
            con.execute("UPDATE backgrounds SET look=? WHERE bg_id=?", (json.dumps(json.loads(b["look"]) | found), b["bg_id"]))


def plan_picture(con, audio: dict, cfg, rng: random.Random, step: int = 0) -> dict | None:
    if audio["own_picture"] and audio["own_judged"] and audio["uses"] == 0 and Path(audio["own_picture"]).exists():
        return {"kind": "own", "clips": [audio["own_picture"]], "ids": ["own"], "why": "the post's own picture"}
    fit, rest = STEPS[step]
    usual = cfg["library"]["background_cooldown_days"]
    rest = usual if rest is None else min(rest, usual)            # a step never asks for a longer rest
    cool = time.time() - rest * 86400
    used = {bg for row in con.execute("SELECT backgrounds FROM renders WHERE audio_id=? OR state IN ('ready','draft')",
                                     (audio["audio_id"],)) for bg in json.loads(row[0])}
    bgs = [dict(r) for r in con.execute("SELECT b.* FROM backgrounds b JOIN accounts s ON "
                                         "s.platform IN ('tiktok','pexels','pixabay') AND s.handle=b.handle WHERE s.active=1 AND b.judged=1 "
                                         "AND (b.last_used_at IS NULL OR b.last_used_at<?)", (cool,))
           if r["bg_id"] not in used and Path(r["path"]).is_file()]
    if not bgs:
        return None
    for b in bgs:                                   # a broken look record is read again by the next judge step
        if not _usable_look(b["vibe"]):
            con.execute("UPDATE backgrounds SET judged=0, vibe=NULL WHERE bg_id=?", (b["bg_id"],))
    bgs = [b for b in bgs if _usable_look(b["vibe"])]
    target, why = target_look(con, audio)
    grade = target_grade(audio)
    for b in bgs:
        emb = _vec(b["vibe"])
        # Unknown look: no preference, but fresh clips first.
        b["score"] = (float(np.dot(target, emb)) - colour_gap(grade, _look(b["look"]).get("grade"))
                      if target is not None else -0.01 * b["uses"])
        b["score"] += rng.uniform(0, 0.015)            # variety among near-equal matches
    bgs.sort(key=lambda b: -b["score"])
    need = video_edges.total_frames(audio["duration"]) / FPS      # the opening and closing need footage too
    plans = []                                       # (times the most-seen clip is seen, rank, plan)
    for rank, b in enumerate(bgs):
        if rank >= 12 and plans:       # further down the look fits less: only when none of the best can fill the time
            break
        if target is not None and b["score"] < fit:
            break
        note = f"{why}; match {b['score']:.2f}"
        if b["duration"] >= need:
            return {"kind": "single", "clips": [b["path"]], "ids": [b["bg_id"]], "why": note}
        chain, total = [b], b["duration"]
        for m in sorted((m for m in bgs if m is not b and joinable(b, m) and (target is None or m["score"] >= fit)),
                        key=lambda m: (m["handle"] != b["handle"], -m["score"])):
            if total >= need:
                break
            if not joinable(chain[-1], m) or any(same_scene(c, m) for c in chain):
                continue
            chain.append(m)
            total += m["duration"] - FADE
        grades = [json.loads(c["look"]).get("grade") for c in chain]
        if len(chain) > 1 and total >= need:
            plans.append((1, rank, {"kind": "joined", "clips": [c["path"] for c in chain], "grades": grades,
                                    "ids": [c["bg_id"] for c in chain], "why": f"{note}; {len(chain)} clips joined"}))
        elif len(chain) >= 3 and 2 * total - FADE >= need and joinable(chain[-1], b):
            plans.append((2, rank, {"kind": "joined", "clips": [c["path"] for c in chain] * 2, "grades": grades * 2,
                                    "ids": [c["bg_id"] for c in chain], "why": f"{note}; {len(chain)} clips joined, twice"}))
        if shots := _look(b["look"]).get("shots"):
            times = math.ceil(video_edges.total_frames(audio["duration"]) / (shots[1] - shots[0]))
            if times <= MAX_LOOPS:
                plans.append((times, rank, {"kind": "loop", "clips": [b["path"]], "ids": [b["bg_id"]],
                                            "shots": shots, "why": f"{note}; montage played {times}x"}))
        elif b["loop_end"] and b["loop_end"] >= 4.0:
            times = math.ceil(need / (b["loop_end"] - FADE))
            if times <= MAX_LOOPS:
                plans.append((times, rank, {"kind": "loop", "clips": [b["path"]], "ids": [b["bg_id"]],
                                            "loop_end": b["loop_end"], "why": f"{note}; looped {times}x"}))
    return min(plans, key=lambda p: p[:2])[2] if plans else None


def picture_track(plan: dict, work: Path, seconds: float) -> tuple[list[str], str, int]:
    """FFmpeg video inputs, filter chain ending in a pad, and the audio input index.
    Grade, join and subtitle in one encode. Only a loop needs a reusable unit."""
    enc = ["-an", "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p"]
    clips = plan["clips"]
    if plan["kind"] in ("own", "single"):
        # Already a silent, sized 30 fps picture. A post's own picture is only as long as its
        # sound, so the end dissolves into its beginning to cover the opening and closing.
        length = media.probe(Path(clips[0]))["video_duration"]
        if plan["kind"] == "single" or length < 2 * FADE:
            return ["-i", clips[0]], "[0:v]", 1
        # Its frame zero belongs to the first moment of the sound, which starts video_edges.START in:
        # until then, under the brightening, the first moments run backwards up to that frame.
        lead = video_edges.START
        again = (f"concat=n=2:v=1,fps={media.FPS}," if media.cuts(Path(clips[0]))["cuts"] else       # a montage has no dissolves
                 f"xfade=transition=fade:duration={FADE}:offset={lead + length - FADE:.3f},")
        return ["-i", clips[0]], (f"[0:v]fps={media.FPS},settb=AVTB,split=3[pre][one][two];"
                                  f"[pre]trim=0:{lead},setpts=PTS-STARTPTS,reverse,fps={media.FPS},settb=AVTB[back];"
                                  f"[back][one]concat=n=2:v=1,fps={media.FPS},settb=AVTB[body];"
                                  f"[body][two]{again}"), 1
    elif plan["kind"] == "loop":
        unit = work / "unit.mp4"
        if plan.get("shots"):
            media.run(["-i", clips[0], "-vf", "trim=start_frame={}:end_frame={},setpts=PTS-STARTPTS".format(*plan["shots"]), *enc, str(unit)])
            return ["-stream_loop", "-1", "-i", str(unit)], "[0:v]", 1
        T, d = plan["loop_end"], FADE
        # unit = A[d:T] with its last d seconds dissolving into A[0:d]; it ends on A[d],
        # which is where the next copy begins, so copies play end to end without a seam.
        graph = (f"[0:v]trim={d}:{T},setpts=PTS-STARTPTS[main];[0:v]trim=0:{d},setpts=PTS-STARTPTS[head];"
                 f"[main][head]xfade=transition=fade:duration={d}:offset={T - 2 * d:.3f}[v]")
        media.run(["-i", clips[0], "-filter_complex", graph, "-map", "[v]", *enc, str(unit)])
        return ["-stream_loop", "-1", "-i", str(unit)], "[0:v]", 1
    else:
        inputs, graph, last, offset = [], [], "[c0]", 0.0
        grades = plan.get("grades") or [None] * len(clips)
        corrections = {}
        for i, c in enumerate(clips):
            inputs += ["-i", c]
            if c not in corrections:
                corrections[c] = grade_match(c, grades[i], grades[0], work) if i and grades[i] and grades[0] else "null"
            fix = corrections[c]
            graph.append(f"[{i}:v]{fix},fps={media.FPS},format=yuv420p,setsar=1,settb=AVTB[c{i}]")
        durs = {c: media.probe(Path(c))["video_duration"] for c in corrections}
        for i in range(1, len(clips)):
            offset += durs[clips[i - 1]] - FADE
            graph.append(f"{last}[c{i}]xfade=transition=fade:duration={FADE}:offset={offset:.3f}[x{i}]")
            last = f"[x{i}]"
        return inputs, ";".join(graph) + ";" + last, len(clips)


def caption(audio: dict, credits: str = "") -> str:
    name = reciter.surah_names().get(audio["surah"], f"Surah {audio['surah']}")
    span = f"{audio['surah']}:{audio['ayah_from']}" + (f"-{audio['ayah_to']}" if audio["ayah_to"] != audio["ayah_from"]
                                                       else "")
    head = f"Surah {name} {span}"
    if audio["reciter"]:
        head += f" | {audio['reciter']}"
    tags = " ".join(db.config()["publish"]["hashtags"])
    return "\n\n".join(filter(None, (head, credits, tags)))


def reframe_ass(text: str, frame: tuple[int, int]) -> str:
    """The engine's portrait subtitles for another frame: every size keeps its share of the frame's
    width, so the words are as large on a phone and the engine's line breaks still hold. The script
    stays 1080 wide, libass scales it to the frame, and the block is kept centred."""
    high = round(media.W * frame[1] / frame[0])
    up = (media.H - high) // 2
    out = []
    section = ""
    for line in text.splitlines():
        if line.startswith("["):
            section = line
        if line.startswith("PlayResY:"):
            line = f"PlayResY: {high}"
        elif section == "[Events]" and line.startswith("Dialogue:"):
            f = line.split(",", 9)
            if int(f[7]):
                f[7] = str(int(f[7]) - up)                                    # MarginV (top of the line)
            line = ",".join(f)
        out.append(line)
    return "\n".join(out) + "\n"


def shade_mask(frame: tuple[int, int], out: Path) -> Path:
    """A soft-edged light patch where the subtitle block sits; black elsewhere (grey PGM)."""
    w, h = frame
    style = json.loads(STYLE.read_text(encoding="utf-8"))
    size = w / media.W                                                      # as reframe_ass sizes and places it
    middle = h / 2 + (style["layout"]["block_center"] - 0.5) * media.H * size
    fall = lambda d, flat, soft: np.exp(-0.5 * (np.maximum(0, d - flat * size) / (soft * size)) ** 2)
    rows = fall(np.abs(np.arange(h) - middle), 60, 90)
    cols = fall(np.abs(np.arange(w) - w / 2), 300, 170)
    out.write_bytes(b"P5 %d %d 255\n" % (w, h) + (255 * np.outer(rows, cols)).round().astype(np.uint8).tobytes())
    return out


MAX_BYTES = 90 * 1024 ** 2         # Buffer takes no file over 100 MB; only long, very grainy pictures come near


def render(audio: dict, picture: Path | dict, out: Path) -> dict:
    job = Path(audio["job_dir"])
    meta = json.loads((job / "job.json").read_text(encoding="utf-8"))
    quality = json.loads((job / "quality.json").read_text(encoding="utf-8"))
    if (meta.get("status") != "pass" or meta.get("fault") or meta.get("degradedChecks")
            or quality.get("status") != "pass"
            or quality.get("issues") or not quality.get("cards")):
        raise RuntimeError("refusing to render: the audio's job did not pass")
    if media.sha256(job / "subtitles.ass") != meta.get("subtitlesSha256"):
        raise RuntimeError("refusing to render: subtitles differ from the approved job")
    if media.sha256(Path(audio["path"])) != meta.get("sha256"):
        raise RuntimeError("refusing to render: the library audio is not the file the job approved")
    plan = picture if isinstance(picture, dict) else {"kind": "single", "clips": [str(picture)]}
    frame = media.probe(Path(plan["clips"][0]))["video"]
    if frame not in ((media.W, media.H), media.LANDSCAPE):
        raise RuntimeError(f"refusing to render: picture frame {frame} is neither portrait nor landscape")
    titles = (job / "subtitles.ass").read_text(encoding="utf-8")
    if frame != (media.W, media.H):
        titles = reframe_ass(titles, frame)
    ass = out.with_name(f".{out.stem}.ass")
    ass.write_text(video_edges.shift_titles(titles), encoding="utf-8")
    target = video_edges.total_frames(audio["duration"]) / FPS
    inputs, chain, index = picture_track(plan, out.parent, target)
    shade = SHADE.format(min(1.0, max(0.0, float(db.config()["look"]["word_shade"]))))
    mask = shade_mask(frame, out.with_name(f".{out.stem}.pgm"))
    graph = (f"{chain}fps={FPS},tpad=stop_mode=clone:stop=3,format=yuv420p,split[clear][dark];"
             f"[dark]{shade}[shaded];[{index + 1}:v]fps={FPS},format=yuv420p[mask];"
             f"[clear][shaded][mask]maskedmerge=planes=1[seen];"
             + video_edges.picture(audio["duration"], frame, "[seen]", "[lit]") +
             f";[lit]ass='{_escape(ass)}':fontsdir='{_escape(FONTS)}'[v]")
    part = out.with_name(f".{out.stem}.part{out.suffix}")
    rate = int(MAX_BYTES * 8 / (target + 2) - 160_000)            # the buffer adds at most two seconds of it
    media.run([*inputs, "-i", audio["path"], "-loop", "1", "-i", str(mask), "-filter_complex", graph,
               "-map", "[v]", "-map", f"{index}:a:0",
               "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-x264-params", "aq-mode=3", "-maxrate", str(rate), "-bufsize", str(2 * rate),
               "-c:a", "aac", "-b:a", "160k",
               "-af", f"volume={media.level_gain(Path(audio['path']))}dB,{video_edges.sound()}", "-t", f"{target:.6f}", "-movflags", "+faststart", str(part)])
    mask.unlink(missing_ok=True)
    ass.unlink(missing_ok=True)
    got = media.probe(part)
    problems = []
    if got["video"] != frame:
        problems.append(f"size {got['video']}")
    if not got["audio"] or abs(got["audio_duration"] - target) > 0.1:
        problems.append("absent or truncated audio")
    if abs(got["duration"] - target) > 0.2:
        problems.append(f"duration {got['duration']:.2f} vs {target:.2f}")
    if got["video_duration"] + 0.001 < target:
        problems.append("picture ends before the fade completes")
    if problems:
        part.unlink(missing_ok=True)
        raise RuntimeError("render check failed: " + "; ".join(problems))
    part.replace(out)
    return {"duration": got["duration"]}


def make_one(con, rng: random.Random | None = None) -> dict | None:
    cfg = db.config()
    rng = rng or random.Random()
    audios = pick_audios(con, cfg)
    if not audios:
        return None
    look_for_cuts(con)
    # The first audio a picture can be found for: an audio with its own picture can go
    # while the others wait for backgrounds.
    failed = set()
    for step, audio in ((n, a) for n in range(len(STEPS)) for a in audios):
        if audio["audio_id"] in failed:
            continue
        plan = None
        try:
            if step == 0:
                audio["duration"] = playable(audio["path"], audio["duration"], last_title(audio))
            plan = plan_picture(con, audio, cfg, rng, step)
            if plan:
                return _make(con, audio, plan)
        except (RuntimeError, OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
            # Keep a few damaged jobs from taking the same three tries every tick. A background's
            # fault is not the recitation's: with that file gone it may go again next time.
            damaged = drop_damaged(con, audio, plan)
            con.execute("UPDATE audio SET compose_retry_at=? WHERE audio_id=?", (time.time() + (0 if damaged else 86400), audio["audio_id"]))
            db.log(con, "compose", f"{audio['audio_id'][:12]}: {type(exc).__name__}: {exc}", "error")
            failed.add(audio["audio_id"])
            if len(failed) >= 3:
                break
    if not failed:
        db.log(con, "compose", f"no usable picture for any of {len(audios)} audio; waiting for backgrounds", "warn")
    return None


def _plays(path: str, seconds: float) -> bool:
    """The clip decodes to (nearly) its full length. When that cannot be found out, it counts."""
    try:
        out = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-map", "0:v:0", "-progress", "pipe:1", "-f", "null", "-"],
                             capture_output=True, text=True, timeout=300).stdout
    except (OSError, subprocess.SubprocessError):
        return True
    return max((int(x[12:]) for x in out.splitlines() if x.startswith("out_time_us=") and x[12:].isdigit()), default=0) >= 0.9e6 * seconds


def _damaged(path: str | Path, digest: str) -> bool:
    """The file is gone or its bytes changed. Not readable right now is not damaged."""
    try:
        return not media.sha256(Path(path)).startswith(digest)
    except FileNotFoundError:
        return True
    except OSError:
        return False


def drop_damaged(con, audio: dict, plan: dict | None) -> int:
    """After a failure: files of this video that changed or vanished (a power cut, a bad disk)
    leave the library, and their posts are fetched again. Returns how many backgrounds left."""
    gone = 0
    if plan and plan["kind"] == "own":
        if not _plays(audio["own_picture"], audio["duration"]):
            con.execute("UPDATE audio SET own_picture=NULL WHERE audio_id=?", (audio["audio_id"],))      # it gets another one
            Path(audio["own_picture"]).unlink(missing_ok=True)
    elif plan:
        for bg_id in dict.fromkeys(plan.get("ids", [])):
            b = con.execute("SELECT item_id, path FROM backgrounds WHERE bg_id=?", (bg_id,)).fetchone()
            if not b or not _damaged(b["path"], bg_id):
                continue
            with db.tx(con):
                con.execute("DELETE FROM backgrounds WHERE bg_id=?", (bg_id,))
                con.execute("UPDATE items SET state='listed', attempts=0, next_try_at=0 WHERE item_id=?", (b["item_id"],))
                db.log(con, "library", f"background {bg_id} is damaged; its post is fetched again", "warn")
            Path(b["path"]).unlink(missing_ok=True)
            gone += 1
    job = Path(audio["job_dir"])
    try:
        facts = {n: json.loads((job / f"{n}.json").read_text(encoding="utf-8")) for n in ("job", "quality", "alignment")}
        whole = bool(facts["alignment"]["cards"]) and not _damaged(job / "subtitles.ass", facts["job"]["subtitlesSha256"])
    except (FileNotFoundError, ValueError, KeyError, TypeError):
        whole = False
    except OSError:
        whole = True
    if not whole or _damaged(audio["path"], audio["audio_id"]):
        intake.refetch(con, audio["audio_id"], "or its subtitles are damaged")
    return gone


def _make(con, audio, plan):
    OUT.mkdir(parents=True, exist_ok=True)
    render_id = f"{audio['audio_id'][:12]}-{'-'.join(i[:6] for i in plan['ids'])}"
    work = db.DATA / "work" / f"render-{render_id}"
    work.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{render_id}.mp4"
    try:
        temp = work / out.name
        render(audio, plan, temp)
        digest = media.sha256(temp)
        temp.replace(out)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    now = time.time()
    with db.tx(con):
        con.execute("INSERT INTO renders(render_id,audio_id,backgrounds,path,duration,caption,state,bytes,created_at,"
                    "sha256) VALUES(?,?,?,?,?,?,?,?,?,?)",
                    (render_id, audio["audio_id"], json.dumps(plan["ids"]), str(out), audio["duration"],
                     caption(audio, stock.credits(con, plan["ids"])), "ready", out.stat().st_size, now, digest))
        con.execute("UPDATE audio SET uses=uses+1, last_used_at=? WHERE audio_id=?", (now, audio["audio_id"]))
        for bg in plan["ids"]:
            con.execute("UPDATE backgrounds SET uses=uses+1, last_used_at=? WHERE bg_id=?", (now, bg))
        if plan["kind"] == "own":         # a post's own picture is used once; later pairings use backgrounds
            con.execute("UPDATE audio SET own_picture=NULL, bytes=bytes-? WHERE audio_id=?",
                        (Path(audio["own_picture"]).stat().st_size, audio["audio_id"]))
    if plan["kind"] == "own":
        Path(audio["own_picture"]).unlink(missing_ok=True)
    with db.tx(con):
        db.log(con, "compose", f"{render_id}: {plan['kind']} picture, {audio['duration']:.0f}s ({plan['why']})")
    return {"render_id": render_id, "kind": plan["kind"], "path": str(out)}
