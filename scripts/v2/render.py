#!/usr/bin/env python3
"""Render a passed v2 job to the primary output (the style's resolution, portrait
1080x1920) and verify it.

A source with the canvas's shape fills it (scaled to cover, centre-cropped).
Any other shape is centred, fitted, over a blurred cover-scaled copy of itself.
The job's
subtitles.ass is burned in with the repo's pinned fonts and the source audio is
kept. Only jobs whose job.json status is "pass" are rendered (fail closed).

  .venv/bin/python scripts/v2/render.py JOB_DIR [--out FILE.mp4] [--preview]

--preview writes a smaller, faster encode for review (same layout and size).
After encoding, the streams, resolution and duration are checked with ffprobe.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RENDER_TIMEOUT = 3600   # s; a hung encoder must not stall a worker (a 6-minute clip takes minutes)
FONTS = ROOT / "assets" / "fonts" / "ttf"
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(ROOT / "scripts"))
import subtitle_layout  # noqa: E402
import video_edges  # noqa: E402
from job_storage import exclusive  # noqa: E402
import present as P  # noqa: E402


def probe(path: Path) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                          "stream=codec_type,width,height,duration:format=duration", "-of", "json", str(path)],
                         check=True, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300).stdout
    return json.loads(out)


def _ass_seconds(stamp: str) -> float:
    h, m, sec = stamp.strip().split(":")
    return int(h) * 3600 + int(m) * 60 + float(sec)


def _escape(path: Path) -> str:
    return str(path).replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def render(job_dir: Path, out: Path, preview: bool = False) -> dict:
    """Verify, then render only from private copies of the approved bytes: the
    job directory or the source may change after verification without effect."""
    with exclusive(job_dir):
        return _render_job(job_dir, out, preview)


def _render_job(job_dir: Path, out: Path, preview: bool) -> dict:
    (job_dir / "render.json").unlink(missing_ok=True)      # an earlier render's approval never covers this one
    with tempfile.TemporaryDirectory(prefix="qp-render-") as pin:
        pin = Path(pin)
        job = json.loads((job_dir / "job.json").read_bytes())
        if job.get("status") != "pass":
            raise SystemExit(f"refusing to render: job status is {job.get('status')!r}")
        ass_bytes = (job_dir / "subtitles.ass").read_bytes()
        if job.get("subtitlesSha256") != hashlib.sha256(ass_bytes).hexdigest():
            raise SystemExit("refusing to render: subtitles.ass does not match the approved job (hash)")
        if not any(line.startswith("Dialogue:") for line in ass_bytes.decode().splitlines()):
            raise SystemExit("refusing to render: subtitles.ass has no dialogue events")
        (pin / "subtitles.ass").write_bytes(ass_bytes)
        source = Path(job["input"])
        if not source.is_absolute():
            source = ROOT / source
        pinned = pin / ("source" + source.suffix)
        shutil.copyfile(source, pinned)
        if _sha256(pinned) != job.get("sha256"):
            raise SystemExit("refusing to render: the source media is not the one the job approved (hash)")
        report = _render(pinned, pin / "subtitles.ass", out, preview)
        report["source"] = str(source)
        tmp = job_dir / f".render.json.{os.getpid()}"
        try:
            tmp.write_text(json.dumps(report, indent=1), encoding="utf-8")
            os.replace(tmp, job_dir / "render.json")
        finally:
            tmp.unlink(missing_ok=True)
        return report


def _render(source: Path, subtitles: Path, out: Path, preview: bool) -> dict:
    """Encode beside `out` and give it that name only once it passes: a killed, hung or failed
    encode never leaves a part of a video under the final name."""
    out.parent.mkdir(parents=True, exist_ok=True)
    ours = re.compile(re.escape(f".{out.stem}.part-") + r"(\d+)-\d+" + re.escape(out.suffix))
    for old in out.parent.iterdir():      # left by a killed render
        if (m := ours.fullmatch(old.name)) and not Path(f"/proc/{m[1]}").exists():
            old.unlink(missing_ok=True)
    part = out.with_name(f".{out.stem}.part-{os.getpid()}-{time.time_ns()}{out.suffix}")
    try:
        report = _encode(source, subtitles, part, preview)
        if report["status"] == "pass":
            os.replace(part, out)
        return {**report, "output": str(out)}
    finally:
        part.unlink(missing_ok=True)


def _encode(source: Path, subtitles: Path, out: Path, preview: bool) -> dict:
    info = probe(source)
    W, H = P.style()["resolution"]["width"], P.style()["resolution"]["height"]
    vstreams = [s for s in info["streams"] if s["codec_type"] == "video"]
    has_video = bool(vstreams)
    duration = float(info["format"]["duration"])
    target = video_edges.total_frames(duration) / video_edges.FPS
    titles = out.with_suffix(".ass")
    fitted = subtitle_layout.apply(subtitles.read_text(encoding="utf-8"), (W, H), P.style(), out.parent)
    titles.write_text(video_edges.shift_titles(fitted), encoding="utf-8")
    ass = f"ass='{_escape(titles)}':fontsdir='{_escape(FONTS)}'"
    lit = video_edges.picture(duration, (W, H), "", "[lit]", live=False) + f";[lit]{ass}[v]"
    if has_video:
        inputs = ["-i", str(source)]
        sw, sh = vstreams[0]["width"], vstreams[0]["height"]
        cover = f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},setsar=1"
        # a picture that ends a few frames before the sound holds its last frame under the last card
        steady = "fps=30,tpad=stop_mode=clone:stop_duration=1"
        if abs(sw / sh - W / H) <= 0.02 * W / H:   # same shape: fill the canvas
            graph = f"[0:v:0]{cover},{steady},{lit}"
        else:
            graph = (f"[0:v:0]split=2[bg][fg];[bg]{cover},gblur=sigma=28,eq=brightness=-0.06[bgr];"
                     f"[fg]scale={W}:{H}:force_original_aspect_ratio=decrease,setsar=1[fgr];"
                     f"[bgr][fgr]overlay=(W-w)/2:(H-h)/2,{steady},{lit}")
    else:
        inputs = ["-f", "lavfi", "-i", f"color=c=#07110f:s={W}x{H}:r=30:d={duration:.6f}", "-i", str(source)]
        graph = f"[0:v]{lit}"
    audio_index = 0 if has_video else 1
    quality = ["-preset", "veryfast", "-crf", "30"] if preview else ["-preset", "medium", "-crf", "18"]
    try:
        subprocess.run(["ffmpeg", "-nostdin", "-y", "-v", "error", *inputs, "-filter_complex", graph, "-map", "[v]",
                        "-map", f"{audio_index}:a:0", "-c:v", "libx264", *quality, "-c:a", "aac", "-b:a", "160k",
                        "-af", video_edges.sound(), "-t", f"{target:.6f}", "-movflags", "+faststart", str(out)],
                       check=True, timeout=RENDER_TIMEOUT)
    finally:
        titles.unlink(missing_ok=True)
    got = probe(out)
    video = [s for s in got["streams"] if s["codec_type"] == "video"]
    audio = [s for s in got["streams"] if s["codec_type"] == "audio"]
    rendered = float(got["format"]["duration"])
    problems = []
    if not video or (video[0]["width"], video[0]["height"]) != (W, H):
        problems.append(f"video stream is not {W}x{H}: {video}")
    if not audio:
        problems.append("no audio stream")
    last_cue = max((_ass_seconds(line.split(",")[2]) for line in subtitles.read_text(encoding="utf-8").splitlines()
                    if line.startswith("Dialogue:")), default=0.0)
    vdur = float(video[0].get("duration") or 0) if video else 0.0
    if vdur + .001 < target:
        problems.append("video stream ends before the fade completes")
    if duration + 0.05 < last_cue:
        problems.append(f"source ends at {duration:.3f}s, before the last cue ({last_cue:.3f}s)")
    if abs(rendered - target) > 0.15:
        problems.append(f"duration {rendered:.3f}s differs from padded duration {target:.3f}s")
    return {"output": str(out), "duration": round(rendered, 3), "sourceDuration": round(duration, 3),
            "problems": problems, "status": "pass" if not problems else "fail"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("job_dir", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--preview", action="store_true")
    args = ap.parse_args()
    report = render(args.job_dir, args.out or args.job_dir / "render.mp4", args.preview)
    print(json.dumps(report, indent=1))
    sys.exit(0 if report["status"] == "pass" else 1)


if __name__ == "__main__":
    main()
