#!/usr/bin/env python3
"""Word-level synthetic benchmark built from Quran.com per-word recitation
segments (independent of this engine). Each clip records every spoken word
token in clip time, so scoring can check card timing word by word, phrase
repeats inside an ayah, word-boundary starts/ends and elongated endings.

Segments are an external forced alignment, not phonetic ground truth: word end
times are refined by frame energy and scoring uses tolerances of hundreds of
milliseconds. Verses whose segment list does not match the canonical word
count are never used.

  .venv/bin/python evaluation/synthetic/build_word_benchmark.py --seed 11 --count 32 \
      --out incoming/evaluation/synthetic/words11
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "models/quran-corpus/quran-uthmani-saheeh-international.json"
CACHE = ROOT / "incoming/evaluation/synthetic/_surah_cache"
API = "https://api.qurancdn.com/api/qdc/audio/reciters/{rid}/audio_files?chapter={surah}&segments=true"
SR = 44100
RECITERS = {7: "alafasy", 6: "husary", 9: "minshawi", 3: "sudais", 10: "shuraim", 5: "rifai",
            2: "abdulbaset", 1: "abdulbaset-mujawwad", 97: "dussary", 4: "shatri", 161: "tunaiji"}
SCENARIOS = ["words_clean", "phrase_repeat", "mid_start", "mid_end", "elongate", "noisy_repeat"]
MAX_AUDIO_BYTES = 25_000_000


def curl(url: str, timeout: int = 300) -> bytes:
    """Fetch with the system curl client (the API rejects Python-urllib's default client)."""
    return subprocess.run(["curl", "-sfL", "--max-time", str(timeout), url], check=True, capture_output=True).stdout


def get_json(url: str) -> dict:
    return json.loads(curl(url, 60))


def surah_assets(rid: int, surah: int) -> tuple[Path, dict] | None:
    folder = CACHE / str(rid)
    folder.mkdir(parents=True, exist_ok=True)
    meta_path = folder / f"{surah:03d}.json"
    if not meta_path.exists():
        meta_path.write_text(json.dumps(get_json(API.format(rid=rid, surah=surah))["audio_files"][0]))
    meta = json.loads(meta_path.read_text())
    if meta.get("file_size", 0) > MAX_AUDIO_BYTES:
        return None
    audio = folder / f"{surah:03d}.mp3"
    if not audio.exists():
        data = curl(meta["audio_url"])
        audio.with_suffix(".part").write_bytes(data)
        audio.with_suffix(".part").rename(audio)
    return audio, meta


def decode_window(path: Path, start: float, end: float) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-i", str(path), "-t", f"{end - start:.3f}",
                          "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


def stretch(audio: np.ndarray, factor: float) -> np.ndarray:
    """Slow a piece down by `factor` with pitch preserved (ffmpeg atempo)."""
    proc = subprocess.run(["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-",
                           "-af", f"atempo={1 / factor:.4f}", "-f", "f32le", "-"],
                          input=audio.tobytes(), check=True, capture_output=True)
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def energy_end(audio: np.ndarray, start: int, end: int, threshold_db: float) -> int:
    hop = int(0.01 * SR)
    for stop in range(end, start + hop, -hop):
        frame = audio[stop - hop:stop]
        if 20 * np.log10(np.sqrt(np.mean(frame ** 2)) + 1e-12) > threshold_db:
            return stop
    return start + hop


def energy_start(audio: np.ndarray, start: int, end: int, threshold_db: float) -> int:
    """First 10 ms frame above threshold: segment starts are contiguous with the
    previous word, so after a pause they precede the audible onset."""
    hop = int(0.01 * SR)
    for begin in range(start, max(start, end - hop), hop):
        frame = audio[begin:begin + hop]
        if 20 * np.log10(np.sqrt(np.mean(frame ** 2)) + 1e-12) > threshold_db:
            return begin
    return start


def verse_words(meta: dict, verses: dict, surah: int) -> dict[int, list[tuple[float, float]]]:
    """Valid per-ayah word spans in seconds: one segment per canonical word, ordered."""
    out = {}
    for timing in meta["verse_timings"]:
        s, a = map(int, timing["verse_key"].split(":"))
        segs = [seg for seg in timing.get("segments", []) if len(seg) >= 3]
        n = len(verses[(s, a)]["words"])
        if [seg[0] for seg in segs] != list(range(1, n + 1)):
            continue
        spans = [(seg[1] / 1000, seg[2] / 1000) for seg in segs]
        if all(e > b for b, e in spans) and all(spans[i][1] <= spans[i + 1][0] + 0.02 for i in range(n - 1)):
            out[a] = spans
    return out


def build_clip(index: int, rng: random.Random, verses: dict, ayah_counts: dict, out: Path) -> dict | None:
    scenario = SCENARIOS[index % len(SCENARIOS)]
    rid = rng.choice(list(RECITERS))
    surah = rng.choice([s for s in ayah_counts if s not in (1, 9) and 4 <= ayah_counts[s] <= 120])
    assets = surah_assets(rid, surah)
    if assets is None:
        return None
    audio_path, meta = assets
    spans = verse_words(meta, verses, surah)
    count = rng.randint(2, 3)
    starts = [a for a in spans if a > 1 and all(a + i in spans for i in range(count))]
    if not starts:
        return None
    first = rng.choice(starts)
    ayahs = [first + i for i in range(count)]
    if sum(len(spans[a]) for a in ayahs) > 45 or spans[ayahs[-1]][-1][1] - spans[ayahs[0]][0][0] > 75:
        return None
    window_start = max(0.0, spans[ayahs[0]][0][0] - 0.4)
    window_end = spans[ayahs[-1]][-1][1] + 0.6
    audio = decode_window(audio_path, window_start, window_end)
    loud = np.percentile(np.abs(audio), 99)
    threshold_db = 20 * np.log10(loud + 1e-9) - 38

    # Spoken plan: list of (ayah, word index) in delivery order.
    plan = [(a, w) for a in ayahs for w in range(len(spans[a]))]
    if scenario in ("phrase_repeat", "noisy_repeat"):
        candidates = [a for a in ayahs if len(spans[a]) >= 4]
        if not candidates:
            return None
        a = rng.choice(candidates)
        k = rng.randint(1, len(spans[a]) - 2)          # last word before going back
        j = rng.choice([0, rng.randint(0, k)])          # restart word
        cut = plan.index((a, k)) + 1
        plan = plan[:cut] + [(a, w) for w in range(j, k + 1)] + plan[cut:]
    if scenario == "mid_start":
        first_n = len(spans[ayahs[0]])
        if first_n < 3:
            return None
        plan = plan[rng.randint(1, first_n - 2):]
    if scenario == "mid_end":
        last_n = len(spans[ayahs[-1]])
        if last_n < 3:
            return None
        plan = plan[:len(plan) - rng.randint(1, last_n - 2)]
    elongate = None
    if scenario == "elongate":
        elongate = (rng.choice(ayahs), rng.uniform(1.5, 1.9))

    # Assemble contiguous runs of the plan from the window audio.
    def sample(t: float) -> int:
        return int(round((t - window_start) * SR))

    pieces, tokens, cursor = [np.zeros(int(rng.uniform(0.3, 0.8) * SR), np.float32)], [], 0
    cursor = len(pieces[0])
    run_start = 0
    while run_start < len(plan):
        run_end = run_start + 1
        while run_end < len(plan) and plan[run_end] == next_word(plan[run_end - 1], spans):
            run_end += 1
        run = plan[run_start:run_end]
        for pos, (a, w) in enumerate(run):
            b, e = spans[a][w]
            seg_start = sample(b)
            nxt = run[pos + 1] if pos + 1 < len(run) else None
            seg_end = sample(spans[nxt[0]][nxt[1]][0]) if nxt else sample(e)
            piece = audio[seg_start:seg_end]
            speech_end = energy_end(audio, seg_start, seg_end, threshold_db) - seg_start
            if elongate and a == elongate[0] and w == len(spans[a]) - 1:
                body = audio[seg_start:seg_start + speech_end]
                tail = audio[seg_start + speech_end:seg_end]
                piece = np.concatenate([stretch(body, elongate[1]), tail])
                speech_end = len(piece) - len(tail)
            if not nxt:
                fade = min(len(piece), int(0.02 * SR))
                piece = piece.copy()
                piece[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
            if pos == 0 and run_start > 0:
                fade = min(len(piece), int(0.02 * SR))
                piece = piece.copy()
                piece[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)
            onset = energy_start(audio, seg_start, seg_start + speech_end, threshold_db) - seg_start
            if elongate and a == elongate[0] and w == len(spans[a]) - 1:
                onset = int(onset * elongate[1])
            tokens.append({"key": f"{surah}:{a}", "word": w, "start": round(cursor / SR, 3),
                           "onset": round((cursor + onset) / SR, 3), "end": round((cursor + speech_end) / SR, 3)})
            pieces.append(piece)
            cursor += len(piece)
        if run_end < len(plan):  # an edit/repeat point: short breath gap
            gap = np.zeros(int(rng.uniform(0.15, 0.45) * SR), np.float32)
            pieces.append(gap)
            cursor += len(gap)
        run_start = run_end
    pieces.append(np.zeros(int(0.8 * SR), np.float32))
    mix = np.concatenate(pieces)
    mix /= max(1e-6, np.max(np.abs(mix))) / 0.8
    mix = mix + np.random.default_rng(rng.randrange(1 << 30)).standard_normal(len(mix)).astype(np.float32) * 10 ** (-62 / 20)
    note = {}
    if scenario == "noisy_repeat":
        snr = rng.choice([10, 14])
        noise = np.cumsum(np.random.default_rng(rng.randrange(1 << 30)).standard_normal(len(mix))).astype(np.float32)
        noise -= np.convolve(noise, np.ones(441) / 441, mode="same")
        noise *= np.sqrt(np.mean(mix[np.abs(mix) > 0.01] ** 2) / (np.mean(noise ** 2) * 10 ** (snr / 10)))
        mix = np.clip(mix + noise, -1, 1)
        note["snrDb"] = snr
    if elongate:
        note["elongated"] = {"ayah": f"{surah}:{elongate[0]}", "factor": round(elongate[1], 2)}
    name = f"w{index:03d}-{scenario}-{RECITERS[rid]}-{surah}_{ayahs[0]}"
    final = out / f"{name}.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-",
                    "-c:a", "pcm_s16le", str(final)], input=mix.astype(np.float32).tobytes(), check=True)
    return {"id": name, "file": final.name, "sha256": hashlib.sha256(final.read_bytes()).hexdigest(),
            "scenario": scenario, "reciter": RECITERS[rid], "degradation": note, "tokens": tokens}


def next_word(item: tuple[int, int], spans: dict) -> tuple[int, int]:
    a, w = item
    return (a, w + 1) if w + 1 < len(spans[a]) else (a + 1, 0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    corpus = json.loads(CORPUS.read_text())
    verses = {(v["surah"], v["ayah"]): v for v in corpus["verses"]}
    ayah_counts: dict[int, int] = {}
    for s, a in verses:
        ayah_counts[s] = max(ayah_counts.get(s, 0), a)
    out = args.out if args.out.is_absolute() else ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    clips, index, attempts = [], 0, 0
    while len(clips) < args.count and attempts < args.count * 20:
        attempts += 1
        clip = build_clip(index, rng, verses, ayah_counts, out)
        if clip:
            clips.append(clip)
            index += 1
    (out / "manifest.json").write_text(json.dumps({"schema": "quran-word-benchmark/v1", "seed": args.seed,
        "truthSource": "Quran.com per-word recitation segments, energy-refined word ends; construction-known edits",
        "clips": clips}, ensure_ascii=False, indent=1))
    print(f"wrote {len(clips)} clips to {out} ({attempts} attempts)")


if __name__ == "__main__":
    main()
