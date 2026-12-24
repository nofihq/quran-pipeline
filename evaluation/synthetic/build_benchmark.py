#!/usr/bin/env python3
"""Build an engine-independent synthetic Quran subtitle benchmark.

Ground truth comes from construction, not from any recognizer: clips are
concatenations of per-ayah EveryAyah recordings, so the passage, the ayah
order, every repeat and every ayah's speech onset/offset are known exactly.
Speech bounds are measured by frame energy on the clean per-ayah audio before
any degradation is applied. Nothing here imports engine code.

Usage:
  .venv/bin/python evaluation/synthetic/build_benchmark.py --seed 1 --count 40 \
      --out incoming/evaluation/synthetic/seed1
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "models/quran-corpus/quran-uthmani-saheeh-international.json"
CACHE = ROOT / "incoming/evaluation/synthetic/_ayah_cache"
SR = 44100
RECITERS = [
    "Alafasy_128kbps", "Husary_128kbps", "Minshawy_Murattal_128kbps",
    "Abdurrahmaan_As-Sudais_192kbps", "Ghamadi_40kbps", "Maher_AlMuaiqly_64kbps",
    "Abdul_Basit_Mujawwad_128kbps", "Saood_ash-Shuraym_128kbps",
    "Yasser_Ad-Dussary_128kbps", "Hani_Rifai_192kbps", "Muhammad_Ayyoub_128kbps",
    "Nasser_Alqatami_128kbps",
]
SCENARIOS = ["clean", "repeat", "tail_cut", "head_cut", "noise", "reverb", "tempo", "phone"]


def fetch(reciter: str, surah: int, ayah: int) -> Path:
    path = CACHE / reciter / f"{surah:03d}{ayah:03d}.mp3"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://everyayah.com/data/{reciter}/{surah:03d}{ayah:03d}.mp3"
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()
        tmp = path.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.rename(path)
    return path


def decode(path: Path) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SR),
                          "-f", "f32le", "-"], check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


def speech_bounds(audio: np.ndarray) -> tuple[float, float]:
    """First/last 20 ms frame within 35 dB of the file's loud frames."""
    hop = int(0.02 * SR)
    frames = len(audio) // hop
    rms = np.sqrt(np.mean(audio[: frames * hop].reshape(frames, hop) ** 2, axis=1) + 1e-12)
    db = 20 * np.log10(rms)
    threshold = max(np.percentile(db, 95) - 35, -60)
    active = np.flatnonzero(db > threshold)
    if not len(active):
        raise ValueError("silent ayah file")
    return active[0] * hop / SR, (active[-1] + 1) * hop / SR


def degrade(wav_in: Path, wav_out: Path, scenario: str, rng: random.Random) -> dict:
    filters, note = [], {}
    if scenario == "reverb":
        delay = rng.choice([60, 90, 140])
        filters.append(f"aecho=0.8:0.7:{delay}|{delay * 2}:0.35|0.2")
        note = {"echoMs": delay}
    elif scenario == "tempo":
        tempo = rng.choice([0.88, 0.93, 1.08, 1.15])
        filters.append(f"atempo={tempo}")
        note = {"tempo": tempo}
    elif scenario == "phone":
        filters.append("highpass=f=300,lowpass=f=3400,acompressor")
        note = {"band": [300, 3400]}
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(wav_in)]
    if filters:
        cmd += ["-af", ",".join(filters)]
    if scenario == "phone":
        tmp = wav_out.with_suffix(".mp3")
        subprocess.run(cmd + ["-ar", "16000", "-b:a", "32k", str(tmp)], check=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(tmp), "-ar", str(SR), str(wav_out)], check=True)
        tmp.unlink()
    else:
        subprocess.run(cmd + ["-ar", str(SR), str(wav_out)], check=True)
    return note


def build_clip(index: int, rng: random.Random, verses: dict, ayah_counts: dict, out: Path) -> dict:
    scenario = SCENARIOS[index % len(SCENARIOS)]
    reciter = rng.choice(RECITERS)
    while True:
        count = rng.randint(2, 4)
        surah = rng.choice([s for s in ayah_counts if s not in (1, 9) and ayah_counts[s] > count])
        start = rng.randint(2, ayah_counts[surah] - count + 1)
        keys = [(surah, start + i) for i in range(count)]
        # Keep clips TikTok-sized; very long ayahs make 2-4 ayah clips too long.
        if sum(len(verses[k]["words"]) for k in keys) <= 60:
            break
    sequence = [{"surah": s, "ayah": a, "part": "full"} for s, a in keys]
    if scenario == "repeat":
        dup = rng.randrange(len(sequence))
        sequence.insert(dup + 1, dict(sequence[dup]))
    pieces, truth, cursor = [], [], 0.0
    gap = np.zeros(int(rng.uniform(0.1, 0.5) * SR), dtype=np.float32)
    lead = np.zeros(int(rng.uniform(0.3, 1.0) * SR), dtype=np.float32)
    pieces.append(lead)
    cursor += len(lead) / SR
    for position, item in enumerate(sequence):
        audio = decode(fetch(reciter, item["surah"], item["ayah"]))
        onset, offset = speech_bounds(audio)
        if scenario == "tail_cut" and position == len(sequence) - 1:
            cut = onset + (offset - onset) * rng.uniform(0.45, 0.8)
            audio = audio[: int(cut * SR)]
            fade = min(len(audio), int(0.03 * SR))
            audio[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
            item["part"], offset = "head_only", cut
        if scenario == "head_cut" and position == 0:
            cut = onset + (offset - onset) * rng.uniform(0.25, 0.55)
            audio = audio[int(cut * SR):]
            fade = min(len(audio), int(0.03 * SR))
            audio[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)
            item["part"], onset, offset = "tail_only", 0.0, offset - cut
        truth.append({**item, "speechStart": round(cursor + onset, 3), "speechEnd": round(cursor + offset, 3)})
        pieces.append(audio)
        cursor += len(audio) / SR
        if position < len(sequence) - 1:
            pieces.append(gap)
            cursor += len(gap) / SR
    pieces.append(np.zeros(int(0.8 * SR), dtype=np.float32))
    mix = np.concatenate(pieces)
    mix /= max(1e-6, np.max(np.abs(mix))) / 0.8
    # Real uploads never contain digital-zero gaps: add a quiet room-tone floor
    # (about -62 dBFS) to every clip, including the "clean" scenario.
    floor = np.random.default_rng(rng.randrange(1 << 30)).standard_normal(len(mix)).astype(np.float32)
    mix = mix + floor * 10 ** (-62 / 20)
    note = {}
    if scenario == "noise":
        snr = rng.choice([8, 12, 18])
        noise = np.random.default_rng(rng.randrange(1 << 30)).standard_normal(len(mix)).astype(np.float32)
        noise = np.cumsum(noise) * 0.02  # brown-ish ambient noise
        noise -= np.convolve(noise, np.ones(441) / 441, mode="same")
        speech_power = np.mean(mix[np.abs(mix) > 0.01] ** 2)
        noise *= np.sqrt(speech_power / (np.mean(noise ** 2) * 10 ** (snr / 10)))
        mix = np.clip(mix + noise, -1, 1)
        note = {"snrDb": snr}
    name = f"syn{index:03d}-{scenario}-{reciter.split('_')[0].lower()}-{surah}_{start}"
    clean_path = out / f"{name}.clean.wav"
    raw = (mix * 32767).astype("<i2").tobytes()
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "s16le", "-ar", str(SR), "-ac", "1", "-i", "-",
                    str(clean_path)], input=raw, check=True)
    final = out / f"{name}.wav"
    note.update(degrade(clean_path, final, scenario, rng))
    clean_path.unlink()
    if scenario == "tempo":
        for row in truth:
            row["speechStart"] = round(row["speechStart"] / note["tempo"], 3)
            row["speechEnd"] = round(row["speechEnd"] / note["tempo"], 3)
    return {"id": name, "file": final.name, "sha256": hashlib.sha256(final.read_bytes()).hexdigest(),
            "scenario": scenario, "reciter": reciter, "degradation": note, "truth": truth}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--count", type=int, default=40)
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
    clips = [build_clip(i, rng, verses, ayah_counts, out) for i in range(args.count)]
    manifest = {"schema": "quran-synthetic-benchmark/v1", "seed": args.seed,
                "truthSource": "construction from per-ayah EveryAyah files; energy-measured speech bounds",
                "clips": clips}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
    print(f"wrote {len(clips)} clips to {out}")


if __name__ == "__main__":
    main()
