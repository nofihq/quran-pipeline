"""ffmpeg helpers shared by the library and the renderer."""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np

W, H = 1080, 1920          # portrait output (config/subtitle_style_v2.json resolution)
LANDSCAPE = (1920, 1080)   # landscape output, for landscape pictures (fullscreen on a turned phone or a TV)
FPS = 30
FILL = 1.45                # a source is enlarged up to this much to fill the frame: 4:3 needs 1.33, a square 1.78
QUIET, LOUD, USUAL, PEAK = -20.0, -11.0, -16.0, -1.5    # LUFS x3, dBFS: outside the first two, sound is brought to USUAL (level_gain)


def frame_for(size: tuple[int, int] | None) -> tuple[int, int]:
    """The output frame a picture keeps: landscape for clearly wide pictures, else portrait."""
    if size and size[0] > size[1] * 1.05:
        return LANDSCAPE
    return (W, H)


def run(args: list[str], timeout: int = 3600) -> None:
    out = subprocess.run(["ffmpeg", "-nostdin", "-y", "-v", "error", *args], capture_output=True, text=True,
                         timeout=timeout)
    if out.returncode:
        raise RuntimeError(f"ffmpeg failed: {out.stderr.strip()[-600:]}")


def probe(path: Path) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                          "stream=codec_type,codec_name,channel_layout,bit_rate,start_time,width,height,duration,r_frame_rate:format=duration", "-of", "json",
                          str(path)], check=True, capture_output=True, text=True, timeout=120).stdout
    info = json.loads(out)
    v = [s for s in info["streams"] if s["codec_type"] == "video"]
    a = [s for s in info["streams"] if s["codec_type"] == "audio"]
    return {"duration": float(info["format"].get("duration") or 0),
            "video": (int(v[0]["width"]), int(v[0]["height"])) if v else None,
            "video_duration": float(v[0].get("duration") or 0) if v else 0.0,
            "audio": bool(a), "audio_duration": float(a[0].get("duration") or 0) if a else 0.0,
            "audio_stream": a[0] if a else {},
            "offset": (float(a[0].get("start_time") or 0) - float(v[0].get("start_time") or 0))
            if v and a else 0.0}


def loudness_seconds(path: Path) -> np.ndarray:
    """The level of each second of the sound, in dB below full scale."""
    # as the engine decodes it: a gap in the timestamps is silence, not closed up
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:a:0", "-af", "aresample=async=1",
                          "-ac", "1", "-ar", "8000", "-f", "f32le", "-"], check=True, capture_output=True, timeout=300).stdout
    x = np.frombuffer(raw, np.float32)
    x = np.pad(x, (0, -len(x) % 8000)).reshape(-1, 8000)
    return 20 * np.log10(np.sqrt((x ** 2).mean(1)) + 1e-6)


def level_gain(path: Path) -> float:
    """dB that bring a recitation posted far too quiet or far too loud to the usual level; 0 for the others.
    Plain gain, never past the peak limit, so nothing is compressed or clipped."""
    told = subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-i", str(path), "-map", "0:a:0", "-af",
                           "ebur128=peak=true", "-f", "null", "-"], check=True, capture_output=True, text=True,
                          timeout=300).stderr.rpartition("Summary:")[2]
    level, peak = (float(re.search(p, told).group(1)) for p in (r"I:\s+(\S+) LUFS", r"Peak:\s+(\S+) dBFS"))
    if not np.isfinite([level, peak]).all() or QUIET <= level <= LOUD:
        return 0.0
    if level > LOUD:
        return round(USUAL - level, 1)
    return round(max(0.0, min(USUAL - level, PEAK - peak)), 1)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fit_filter(size: tuple[int, int] | None, frame: tuple[int, int] | None = None) -> str:
    """A source fills the frame, enlarged and cut at its edges, never stretched. One of a very different
    shape (a square) would lose too much of itself: it sits centred over a blurred copy."""
    fw, fh = frame or frame_for(size)
    cover = f"scale={fw}:{fh}:force_original_aspect_ratio=increase,crop={fw}:{fh},setsar=1"
    if size and 1 / FILL <= size[0] / size[1] * fh / fw <= FILL:
        return cover
    return (f"split=2[bg][fg];[bg]{cover},gblur=sigma=28,eq=brightness=-0.06[bgr];"
            f"[fg]scale={fw}:{fh}:force_original_aspect_ratio=decrease,setsar=1[fgr];"
            f"[bgr][fgr]overlay=(W-w)/2:(H-h)/2")


def picture_area(path: Path, frame: tuple[int, int]) -> tuple[int, int]:
    """Find a centred picture inside a normalized background with baked-in black bars.

    Require opposite, nearly symmetric black bands throughout the samples and a
    sharp step into the picture. Leave fades, dark skies and blurred fills alone.
    """
    w, h = frame
    frames = small_frames(path, fps=1, w=w // 4, h=h // 4)
    if len(frames) < 2:
        return frame

    def inset(rows: np.ndarray) -> int:
        # Each row represents four pixels. Allow for one resampled boundary row.
        active = np.flatnonzero(rows.mean(axis=1).max(axis=0) > 5)
        if not active.size:
            return 0
        left, right = int(active[0]), rows.shape[2] - 1 - int(active[-1])
        if min(left, right) < 4 or abs(left - right) > 2 or max(left, right) > rows.shape[2] * .42:
            return 0
        for edge, n in ((rows, left), (rows[:, :, ::-1], right)):
            if edge[:, :, :n-1].max() > 15 or edge[:, :, n:n+2].mean(axis=1).max() < 22:
                return 0
        return 4 * (max(left, right) + 1)

    return w - 2 * inset(frames), h - 2 * inset(frames.transpose(0, 2, 1))


def cancels_in_mono(src: Path) -> bool:
    """One stereo channel is the other upside down: mixed to one channel, as recognition and a
    phone's speaker do, the voice all but vanishes. Ordinary recitations keep 55% or more of
    their level, one silent channel leaves 50%, the post this was found on kept 8%."""
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(src), "-map", "0:a:0", "-ac", "2", "-ar", "8000",
                          "-f", "f32le", "-"], capture_output=True, timeout=600).stdout
    x = np.frombuffer(raw[:len(raw) // 8 * 8], np.float32).reshape(-1, 2)
    if not len(x):
        return False
    level = float(np.sqrt((x ** 2).mean(0)).max())
    return level > 1e-3 and float(np.sqrt((x.mean(1) ** 2).mean())) < 0.25 * level


def library_audio(src: Path, base: Path, info: dict) -> Path:
    """Preserve the source packets when possible (AAC of a video, MP3 of a photo post). A lossy
    transcode can erase recognition evidence, especially on repeated or soft words."""
    stream = info["audio_stream"]
    if stream.get("channel_layout") == "stereo" and cancels_in_mono(src):
        dst = base.with_suffix(".opus")
        run(["-i", str(src), "-vn", "-map", "0:a:0", "-fflags", "+bitexact", "-map_metadata", "-1", "-af",
             "pan=stereo|c0=c0|c1=-1*c1", "-ar", "48000", "-c:a", "libopus", "-b:a", "96k", str(dst)])
        return dst
    kept = {"aac": ".m4a", "mp3": ".mp3"}.get(stream.get("codec_name"))
    if (kept and stream.get("channel_layout") in ("mono", "stereo")
            and 0 < int(stream.get("bit_rate") or 0) <= 192000 and abs(info["offset"]) <= 0.02):
        dst = base.with_suffix(kept)
        try:
            # an MP3's own info frame would shift the sound by some ms
            bare = ["-id3v2_version", "0", "-write_xing", "0"] if kept == ".mp3" else []
            run(["-i", str(src), "-map", "0:a:0", "-map_metadata", "-1", "-fflags", "+bitexact", *bare,
                 "-c:a", "copy", str(dst)])
            # some uploads change their channel layout partway through; a copy keeps that, and
            # every later step fails on it, so the copy must play as one channel to the end
            run(["-i", str(dst), "-ac", "1", "-f", "null", "-"])
            if kept == ".mp3" and abs(probe(dst)["audio_duration"] - info["audio_duration"]) > 0.1:
                raise RuntimeError("the copy does not tell its length")      # a changing bit rate
            return dst
        except RuntimeError:
            dst.unlink(missing_ok=True)
    dst = base.with_suffix(".opus")
    extract_audio(src, dst)
    return dst


def extract_audio(src: Path, dst: Path, start: float = 0.0, end: float | None = None) -> None:
    span = ["-ss", f"{start:.3f}"] + (["-to", f"{end:.3f}"] if end is not None else [])
    try:
        run(["-i", str(src), *span, "-vn", "-map", "0:a:0", "-fflags", "+bitexact", "-map_metadata", "-1", "-ac", "2", "-ar", "48000",
             "-c:a", "libopus", "-b:a", "96k", str(dst)])
    except RuntimeError as e:
        if "channel layout" not in str(e):
            raise
        # Some phone uploads label two ordinary channels as an odd layout (e.g. LFE+LFE2)
        # that the resampler (and pan) refuse; channelmap relabels the first two by position.
        run(["-i", str(src), *span, "-vn", "-map", "0:a:0", "-fflags", "+bitexact", "-map_metadata", "-1", "-af", "channelmap=map=0-FL|1-FR:channel_layout=stereo", "-ar", "48000",
             "-c:a", "libopus", "-b:a", "96k", str(dst)])


def picture(src: Path, dst: Path, start: float, end: float, size) -> None:
    """A silent 30 fps H.264 copy of src[start:end] in the frame its shape calls for
    (1080x1920 portrait or 1920x1080 landscape), no audio."""
    graph = f"[0:v:0]{fit_filter(size)},fps={FPS},format=yuv420p[v]"
    run(["-ss", f"{start:.3f}", "-to", f"{end:.3f}", "-i", str(src), "-filter_complex", graph, "-map", "[v]",
         "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "21", "-movflags", "+faststart", str(dst)])


def upright(src: Path, dst: Path) -> None:
    """A landscape video in the middle of a black 1080x1920 frame: what a phone shows of it anyway."""
    run(["-i", str(src), "-vf", f"scale={W}:-2,pad={W}:{H}:0:(oh-ih)/2:black,setsar=1", "-c:v", "libx264", "-preset", "medium",
         "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart", str(dst)])


def small_frames(path: Path, fps: float = 5.0, w: int = 48, h: int = 85, gray: bool = True) -> np.ndarray:
    pix = "gray" if gray else "rgb24"
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-vf", f"fps={fps},scale={w}:{h}",
                          "-f", "rawvideo", "-pix_fmt", pix, "-"], check=True, capture_output=True,
                         timeout=600).stdout
    c = 1 if gray else 3
    n = len(raw) // (w * h * c)
    a = np.frombuffer(raw[: n * w * h * c], np.uint8).reshape(n, h, w, c).astype(np.float32)
    return a[..., 0] if gray else a


def loop_point(path: Path, duration: float, fade: float = 1.0) -> float | None:
    """The end time (s) whose frame best matches the start, for a seamless crossfade loop.
    Searched in the last 45% of the clip; None when no end is close enough to hide the seam."""
    fps = 5.0
    f = small_frames(path, fps)
    if len(f) < 10:
        return None
    head = f[: max(1, int(fade * fps))].mean(axis=0)
    lo = int(len(f) * 0.55)
    best, best_err = None, None
    for i in range(lo, len(f)):
        tail = f[max(0, i - int(fade * fps)): i + 1].mean(axis=0)
        err = float(np.mean(np.abs(tail - head)))
        if best_err is None or err < best_err:
            best, best_err = i, err
    # Mean absolute difference on 0-255 grey: under ~18 a 1 s dissolve reads as motion, not a cut.
    if best is None or best_err > 18.0:
        return None
    return min(duration, (best + 1) / fps)


def cuts(path: Path) -> dict:
    """What a clip does by itself, in frames: "cuts", where it changes to another picture, as photo
    montages do, and with any, "shots", the part that can repeat with straight cuts: no half pictures
    at its ends, and not the same picture last and first.
    A jump in one frame counts only when the picture is another one afterwards. A sun flare or a
    flicker leaves it alike, as a whole or in its detail (measured on 965 clips, 26 December 2026)."""
    f = small_frames(path, fps=FPS, w=32, h=32)
    if len(f) < 8:
        return {"cuts": []}
    step = np.abs(np.diff(f, axis=0)).mean(axis=(1, 2))
    at = []
    for i, d in enumerate(step):
        near = np.r_[step[max(0, i - 6): i], step[i + 1: i + 7]]
        if d <= 4 or d < near.max() or d <= 5 * np.median(near) + 2:
            continue
        before, after = f[max(0, i - 2)], f[min(len(f) - 1, i + 3)]
        if _alike(before, after) < 0.8 or _alike(_detail(before), _detail(after)) < 0.3:
            at.append(i + 1)
    if not at:
        return {"cuts": []}
    edges = [0, *at, len(f)]
    first, last, usual = 0, len(edges) - 1, float(np.median(np.diff(edges)))
    if len(at) >= 3:
        first += edges[1] - edges[0] < 0.6 * usual
        last -= edges[-1] - edges[-2] < 0.6 * usual
    middle = lambda n: f[(edges[n] + edges[n + 1]) // 2]  # noqa: E731
    if last - first > 2 and _alike(middle(first), middle(last - 1)) > 0.95:
        last -= 1
    return {"cuts": at, "shots": [edges[first], edges[last]]}


def _alike(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1]) if min(a.std(), b.std()) > 1e-3 else 0.0


def _detail(x: np.ndarray, r: int = 4) -> np.ndarray:
    """A small grey picture without its broad light and dark."""
    w = 2 * r + 1
    s = np.pad(np.pad(x, r, mode="edge").cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    return x - (s[w:, w:] - s[:-w, w:] - s[w:, :-w] + s[:-w, :-w]) / w ** 2


def look(path: Path) -> dict:
    """A small colour/motion signature; its "grade" keeps joined backgrounds alike in colour."""
    f = small_frames(path, fps=2.0, w=32, h=56, gray=False)
    if not len(f):
        return {}
    hsv = _hsv(f / 255.0)
    hist, _ = np.histogramdd(hsv.reshape(-1, 3), bins=(8, 3, 3), range=((0, 1), (0, 1), (0, 1)))
    hist = (hist / hist.sum()).ravel()
    gray = f.mean(axis=3)
    grade = colour_grade(f)
    motion = float(np.mean(np.abs(np.diff(gray, axis=0)))) if len(gray) > 1 else 0.0
    return {"hist": [round(float(x), 5) for x in hist], "brightness": grade["brightness"],
            "motion": round(motion, 3), "grade": grade}


def colour_grade(rgb: np.ndarray) -> dict:
    """What a camera filter or colour edit changes across a whole clip (RGB frames, 0-255)."""
    rgb = np.asarray(rgb, np.float32)
    gray = rgb.mean(axis=-1)
    return {"brightness": round(float(gray.mean()), 2), "contrast": round(float(gray.std()), 2),
            "saturation": round(float(_hsv(rgb / 255.0)[..., 1].mean()) * 255, 2),
            "warmth": round(float((rgb[..., 0] - rgb[..., 2]).mean()), 2)}


def grade_distance(a: dict, b: dict) -> float:
    """How far apart two clips' colour grades are, in rough 'noticeable steps' (1 ~ just visible)."""
    ga, gb = a.get("grade"), b.get("grade")
    if not ga or not gb:
        return 9.0
    steps = {"brightness": 25.0, "contrast": 12.0, "saturation": 30.0, "warmth": 15.0}
    return float(max(abs(ga[k] - gb[k]) / v for k, v in steps.items()))


def _hsv(rgb: np.ndarray) -> np.ndarray:
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx, mn = rgb.max(-1), rgb.min(-1)
    d = mx - mn + 1e-9
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) / 6
    s = np.where(mx > 0, (mx - mn) / (mx + 1e-9), 0)
    return np.stack([h, s, mx], -1)
