#!/usr/bin/env python3
"""Training clips for the repeat-aware aligner model.

Every clip is cut from a Quran.com recitation at word boundaries given by the
recitation's per-word segments, so its label is exact canonical text. A share
of clips contain a constructed restart: the reciter stops after word m, pauses,
and goes back to an earlier word k, exactly as reciters repeat phrases. The
label then contains the repeated words twice, so the model learns to emit every
spoken copy instead of suppressing the first one.

Labels use the model's own vocabulary restricted to plain-letter pieces
(normalised letters, word-initial pieces carry the word marker).
"""
from __future__ import annotations

import json
import random
import re
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/v2"))
from align import norm  # noqa: E402

DATA = ROOT / "incoming/training/qdc"
CORPUS = ROOT / "models/quran-corpus/quran-uthmani-saheeh-international.json"
VOCAB = ROOT / "models/tilawa-v0.2.0/vocab.json"
SR = 16000
HOP = 160  # 10 ms energy frames


# --------------------------------------------------------------------------- tokenizer

@lru_cache(None)
def _pieces() -> tuple[dict[str, int], dict[str, int], int]:
    vocab = {int(k): v for k, v in json.loads(VOCAB.read_text()).items()}
    initial, inner = {}, {}
    marker = next(i for i, p in vocab.items() if p == "▁")
    for i, p in vocab.items():
        body = p[1:] if p.startswith("▁") else p
        if not body or not re.fullmatch(r"[ء-ي]+", body) or norm(body) != body:
            continue
        (initial if p.startswith("▁") else inner)[body] = i
    return initial, inner, marker


@lru_cache(None)
def tokenize_word(word: str) -> tuple[int, ...]:
    """Fewest pieces spelling the normalised word; the first piece carries the
    word marker (or the bare marker precedes an inner piece)."""
    initial, inner, marker = _pieces()
    text = re.sub(r"[^ء-ي]", "", norm(word))  # drop pause marks and spaces
    n = len(text)
    if not n:
        return ()
    best: list[tuple[int, tuple[int, ...]] | None] = [None] * (n + 1)
    for j in range(1, n + 1):  # first piece
        if text[:j] in initial:
            best[j] = (1, (initial[text[:j]],))
        elif text[:j] in inner and (best[j] is None or best[j][0] > 2):
            best[j] = (2, (marker, inner[text[:j]]))
    for i in range(1, n):
        if best[i] is None:
            continue
        for j in range(i + 1, n + 1):
            if text[i:j] in inner:
                cand = (best[i][0] + 1, best[i][1] + (inner[text[i:j]],))
                if best[j] is None or cand[0] < best[j][0]:
                    best[j] = cand
    if best[n] is None:
        raise ValueError(f"cannot spell {word!r} ({text!r}) with plain pieces")
    return best[n][1]


# --------------------------------------------------------------------------- recitations

@lru_cache(None)
def corpus_words() -> dict[tuple[int, int], list[str]]:
    verses = json.loads(CORPUS.read_text())["verses"]
    return {(v["surah"], v["ayah"]): [w["arabic"] for w in v["words"]] for v in verses}


class Recitation:
    """One reciter x surah: int16 audio, ordered word records and pause-aware cuts."""

    def __init__(self, meta_path: Path):
        meta = json.loads(meta_path.read_text())
        self.rid, self.surah = meta["rid"], meta["surah"]
        self.audio = np.load(meta_path.with_suffix(".npy"), mmap_mode="r")
        n = len(self.audio) // HOP
        frames = np.asarray(self.audio[:n * HOP], np.float32).reshape(n, HOP) / 32768
        self.env = 20 * np.log10(np.sqrt((frames ** 2).mean(1)) + 1e-9)
        self.floor = float(np.percentile(self.env, 10))
        words = corpus_words()
        # runs of consecutive ayahs that all have word spans
        self.runs: list[list[dict]] = []
        run: list[dict] = []
        for ayah in range(1, meta["ayahs"] + 1):
            spans = meta["spans"].get(str(ayah))
            if spans is None:
                if run:
                    self.runs.append(run)
                run = []
                continue
            for w, (s, e) in enumerate(spans):
                run.append({"ayah": ayah, "word": w, "start": s, "end": e,
                            "tokens": tokenize_word(words[(self.surah, ayah)][w]), "first": w == 0,
                            "last": w == len(spans) - 1})
        if run:
            self.runs.append(run)
        self.runs = [r for r in self.runs if len(r) >= 2]

    def quiet(self, t: float, before: float, after: float) -> float:
        """Time of the quietest 10 ms frame in [t-before, t+after]."""
        a = min(len(self.env) - 1, max(0, int((t - before) * 100)))
        b = min(len(self.env), max(a + 1, int((t + after) * 100)))
        return (a + int(np.argmin(self.env[a:b]))) / 100

    def pause_at(self, t: float) -> bool:
        """A real pause (>= 120 ms near the noise floor) close to time t."""
        a, b = max(0, int((t - 0.25) * 100)), min(len(self.env), int((t + 0.25) * 100))
        low = self.env[a:b] < self.floor + 10
        best = cur = 0
        for v in low:
            cur = cur + 1 if v else 0
            best = max(best, cur)
        return best >= 12

    def start_cut(self, w: dict, prev: dict | None) -> float:
        lo = (w["start"] - prev["end"]) / 2 + 0.05 if prev else 0.25
        return self.quiet(w["start"], min(0.3, lo), 0.04)

    def end_cut(self, w: dict, nxt: dict | None) -> float:
        hi = (nxt["start"] - w["end"]) / 2 + 0.05 if nxt else 0.3
        return self.quiet(w["end"], 0.04, min(0.4, hi))

    def piece(self, a: float, b: float) -> np.ndarray:
        return np.asarray(self.audio[max(0, int(a * SR)):max(0, int(b * SR))], np.float32) / 32768


def load_all(exclude: set[tuple[int, int]] = frozenset()) -> list[Recitation]:
    recs = []
    for meta in sorted(DATA.glob("*/*.json")):
        rec = Recitation(meta)
        if (rec.rid, rec.surah) not in exclude and rec.runs:
            recs.append(rec)
    return recs


# --------------------------------------------------------------------------- clip sampling

def _boundary_ok(rec: Recitation, run: list[dict], i: int, start: bool) -> bool:
    w = run[i]
    if (start and w["first"]) or (not start and w["last"]):
        return True
    t = w["start"] if start else w["end"]
    return rec.pause_at(t)


def sample_clip(rec: Recitation, rng: random.Random, repeat_p: float = 0.4,
                delete_p: float = 0.0) -> tuple[np.ndarray, list[int], dict]:
    run = rng.choice(rec.runs)
    target = rng.uniform(3.0, 22.0)
    starts = [i for i in range(len(run) - 1) if _boundary_ok(rec, run, i, True)] or [0]
    i0 = rng.choice(starts)
    j = i0
    while j + 1 < len(run) and run[j]["end"] - run[i0]["start"] < target:
        j += 1
    ends = [k for k in range(i0 + 1, j + 1) if _boundary_ok(rec, run, k, False)] or [j]
    i1 = max(ends) if rng.random() < 0.7 else rng.choice(ends)
    words = run[i0:i1 + 1]
    prev = run[i0 - 1] if i0 > 0 else None
    nxt = run[i1 + 1] if i1 + 1 < len(run) else None
    a, b = rec.start_cut(words[0], prev), rec.end_cut(words[-1], nxt)
    if rng.random() < 0.5:  # abrupt start, as when a clip is cut right at the first word
        span = rec.env[int(a * 100):int(words[0]["end"] * 100) + 1]
        if len(span):
            onset = a + int(np.argmax(span > rec.floor + 12)) / 100
            a = max(a, onset - rng.uniform(0.0, 0.06))
    info = {"rid": rec.rid, "surah": rec.surah, "ayah": words[0]["ayah"], "word": words[0]["word"], "repeat": None,
            "deleted": None}
    if len(words) >= 3 and rng.random() < delete_p:
        # One interior word removed from the audio and from the label, as when a
        # reciter skips a word or a creator cuts one out. The model must emit
        # nothing for it, however predictable the word is from its context.
        d = rng.randrange(1, len(words) - 1)
        stop = rec.start_cut(words[d], words[d - 1])
        resume = rec.end_cut(words[d], words[d + 1])
        left, right = rec.piece(a, stop), rec.piece(resume, b)
        if rng.random() < 0.5:  # closed: a 10 ms crossfade
            x = min(160, len(left), len(right))
            ramp = np.linspace(0, 1, x, dtype=np.float32)
            joint = left[len(left) - x:] * (1 - ramp) + right[:x] * ramp
            audio = np.concatenate([left[:len(left) - x], joint, right[x:]])
        else:  # a pause of background at the recording's floor
            n = int(rng.uniform(0.15, 0.8) * SR)
            level = 10 ** (rec.floor / 20)
            gap = np.random.default_rng(rng.randrange(1 << 30)).standard_normal(n).astype(np.float32) * level
            audio = np.concatenate([left, gap, right])
        spoken = words[:d] + words[d + 1:]
        info["deleted"] = d
    elif len(words) >= 3 and rng.random() < repeat_p:
        # stop after word m, pause, restart at word k <= m (a phrase or single-word repeat)
        m = rng.randrange(1, len(words) - 1) if rng.random() < 0.8 else len(words) - 1
        k = rng.randrange(max(0, m - 6), m + 1)
        stop = rec.end_cut(words[m], words[m + 1] if m + 1 < len(words) else nxt)
        restart = rec.start_cut(words[k], words[k - 1] if k > 0 else prev)
        gap = np.zeros(int(rng.uniform(0.0, 0.7) * SR), np.float32)
        audio = np.concatenate([rec.piece(a, stop), gap, rec.piece(restart, b)])
        spoken = words[:m + 1] + words[k:]
        info["repeat"] = (m, k)
    else:
        audio = rec.piece(a, b)
        spoken = words
    labels = [t for w in spoken for t in w["tokens"]]
    # the words as said, and where the reciter breaks (a stop form before, a start
    # form after): a restart, or a real pause inside the clip
    info["spoken"] = [(rec.surah, w["ayah"], w["word"]) for w in spoken]
    info["breaks"] = [i for i in range(len(spoken) - 1)
                      if (info["repeat"] and i == info["repeat"][0])
                      or (spoken[i + 1] is run[run.index(spoken[i]) + 1] if run.index(spoken[i]) + 1 < len(run) else False)
                      and rec.pause_at(spoken[i]["end"])]
    return audio, labels, info


def augment(audio: np.ndarray, rng: random.Random, geometry: bool = True) -> np.ndarray:
    from scipy.signal import fftconvolve, resample_poly
    if geometry and rng.random() < 0.5:
        up, down = rng.choice([(9, 10), (19, 20), (21, 20), (11, 10), (23, 25), (27, 25)])
        audio = resample_poly(audio, up, down).astype(np.float32)
    if rng.random() < 0.35:  # synthetic room: exponentially decaying noise impulse response
        rt = rng.uniform(0.15, 0.8)
        n = int(rt * SR)
        ir = np.random.default_rng(rng.randrange(1 << 30)).standard_normal(n).astype(np.float32)
        ir *= np.exp(-6.9 * np.arange(n) / n).astype(np.float32)
        ir[0] = 1.0 / rng.uniform(0.2, 0.7)
        wet = fftconvolve(audio, ir)[:len(audio)].astype(np.float32)
        audio = wet / (np.abs(wet).max() + 1e-6) * (np.abs(audio).max() + 1e-6)
    if rng.random() < 0.5:
        gen = np.random.default_rng(rng.randrange(1 << 30))
        noise = gen.standard_normal(len(audio)).astype(np.float32)
        colour = rng.choice(["white", "pink", "brown"])
        if colour != "white":
            spec = np.fft.rfft(noise)
            f = np.arange(len(spec)) + 1.0
            spec /= np.sqrt(f) if colour == "pink" else f
            noise = np.fft.irfft(spec, len(noise)).astype(np.float32)
        snr = rng.uniform(8, 35)
        power = float(np.mean(audio ** 2)) + 1e-9
        noise *= np.sqrt(power / (np.mean(noise ** 2) + 1e-12) / 10 ** (snr / 10))
        audio = audio + noise
    if rng.random() < 0.25:  # band limiting, as from phone recordings and lossy re-encodes
        from scipy.signal import butter, sosfilt
        sos = butter(6, rng.uniform(3500, 7500), "low", fs=SR, output="sos")
        audio = sosfilt(sos, audio).astype(np.float32)
    if rng.random() < 0.3:  # lossy re-encode (social video audio is AAC/Opus at modest bitrates)
        audio = codec(audio, rng)
    if not geometry:
        return audio.astype(np.float32)
    pad_a = int(rng.uniform(0, 0.6) * SR) if rng.random() < 0.4 else 0
    pad_b = int(rng.uniform(0, 0.8) * SR) if rng.random() < 0.6 else 0
    floor = np.random.default_rng(rng.randrange(1 << 30)).standard_normal(pad_a + pad_b).astype(np.float32) * 1e-4
    audio = np.concatenate([floor[:pad_a], audio, floor[pad_a:]])
    return (audio * rng.uniform(0.3, 1.0) / (np.abs(audio).max() + 1e-6)).astype(np.float32)


def creator_fx(audio: np.ndarray, rng: random.Random) -> np.ndarray:
    """Effects short-video creators put on recitations: a long dark hall reverb
    with a wet-heavy mix, a sustained drone or pad under the voice, muffling
    low-pass, heavy compression and slapback echo. Each degrades consonants
    while the words are still said (the label is unchanged)."""
    from scipy.signal import butter, fftconvolve, sosfilt
    g = np.random.default_rng(rng.randrange(1 << 30))
    n = len(audio)
    rms = lambda x: float(np.sqrt(np.mean(x ** 2))) + 1e-9
    out = audio.astype(np.float32)
    level = rms(out)
    if rng.random() < 0.8:
        rt = rng.uniform(1.0, 4.0)
        m = int(min(rt, 3.0) * SR)
        ir = g.standard_normal(m) * np.exp(-6.9 * np.arange(m) / (rt * SR))
        ir = sosfilt(butter(2, rng.uniform(1800, 6000), "low", fs=SR, output="sos"), ir)
        ir[:int(rng.uniform(0.01, 0.04) * SR)] = 0  # pre-delay
        wet = fftconvolve(out, ir)[:n]
        mix = rng.uniform(0.35, 0.85)
        out = (1 - mix) * out / rms(out) + mix * wet / rms(wet)
    if rng.random() < 0.3:
        d = int(rng.uniform(0.12, 0.4) * SR)
        fb = rng.uniform(0.25, 0.5)
        echo = out.copy()
        for k in range(1, 4):
            if d * k < n:
                echo[d * k:] += out[:n - d * k] * fb ** k
        out = echo
    if rng.random() < 0.7:
        t = np.arange(n) / SR
        f0 = rng.uniform(55, 220)
        bed = np.zeros(n)
        for root in [1.0] + ([1.5] if rng.random() < 0.5 else []) + ([2.0] if rng.random() < 0.5 else []):
            for h in range(1, rng.randint(3, 8)):
                lfo = 1 + 0.3 * np.sin(2 * np.pi * rng.uniform(0.05, 0.5) * t + rng.random() * 6.28)
                bed += lfo * np.sin(2 * np.pi * f0 * root * h * (1 + g.normal(0, 0.003)) * t + rng.random() * 6.28) \
                    / h ** rng.uniform(0.7, 1.5)
        bed = sosfilt(butter(2, rng.uniform(800, 2500), "low", fs=SR, output="sos"), bed)
        snr = rng.uniform(0, 15)
        out = out / rms(out) + bed / rms(bed) * 10 ** (-snr / 20)
    if rng.random() < 0.4:
        out = sosfilt(butter(4, rng.uniform(1200, 3500), "low", fs=SR, output="sos"), out)
    if rng.random() < 0.5:
        drive = rng.uniform(2, 8)
        x = out / (np.abs(out).max() + 1e-9)
        out = np.tanh(drive * x) / np.tanh(drive)
    return (out / rms(out) * level).astype(np.float32)


def augment_pair(audio: np.ndarray, rng: random.Random, fx: float) -> tuple[np.ndarray, np.ndarray]:
    """(clean, degraded) of equal length: the same speed change and padding, but
    only the degraded copy gets noise, rooms, codecs and creator effects. A
    teacher listening to the clean copy says where speech is."""
    from scipy.signal import resample_poly
    if rng.random() < 0.5:
        up, down = rng.choice([(9, 10), (19, 20), (21, 20), (11, 10), (23, 25), (27, 25)])
        audio = resample_poly(audio, up, down).astype(np.float32)
    clean = audio
    if rng.random() < fx:
        audio = creator_fx(audio, rng)
        if rng.random() < 0.3:
            audio = codec(audio, rng)
    else:
        audio = augment(audio, rng, geometry=False)
    pad_a = int(rng.uniform(0, 0.6) * SR) if rng.random() < 0.4 else 0
    pad_b = int(rng.uniform(0, 0.8) * SR) if rng.random() < 0.6 else 0
    floor = np.random.default_rng(rng.randrange(1 << 30)).standard_normal(pad_a + pad_b).astype(np.float32) * 1e-4
    gain = rng.uniform(0.3, 1.0)
    out = []
    audio = np.pad(audio[:len(clean)], (0, max(0, len(clean) - len(audio))))
    for x in (clean, audio):
        x = np.concatenate([floor[:pad_a], x, floor[pad_a:]])
        out.append((x * gain / (np.abs(x).max() + 1e-6)).astype(np.float32))
    return out[0], out[1]


def codec(audio: np.ndarray, rng: random.Random) -> np.ndarray:
    import subprocess
    fmt = rng.choice([("aac", "adts", ["-b:a", rng.choice(["32k", "48k", "64k", "96k"])]),
                      ("libopus", "ogg", ["-b:a", rng.choice(["16k", "24k", "32k"])]),
                      ("libmp3lame", "mp3", ["-b:a", rng.choice(["48k", "64k"])])])
    try:
        enc = subprocess.run(["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-",
                              "-c:a", fmt[0], *fmt[2], "-f", fmt[1], "-"], input=audio.astype(np.float32).tobytes(),
                             capture_output=True, check=True, timeout=30).stdout
        dec = subprocess.run(["ffmpeg", "-v", "error", "-i", "-", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                             input=enc, capture_output=True, check=True, timeout=30).stdout
        out = np.frombuffer(dec, np.float32)
        return out[:len(audio)].copy() if len(out) >= len(audio) * 0.9 else audio
    except subprocess.SubprocessError:
        return audio


# --------------------------------------------------------------------------- creator audio

CREATOR_CACHE = ROOT / "incoming/training/creator_cache"


class CreatorRecitation:
    """A selected creator's post that the engine passed: the creator's own audio
    (their reverb, drones and mastering) with canonical words and times. Cached
    once by scripts/v2/train/creator_cache.py as int16 audio plus a word list."""

    def __init__(self, meta_path: Path):
        meta = json.loads(meta_path.read_text())
        self.name = meta["name"]
        self.audio = np.load(meta_path.with_suffix(".npy"), mmap_mode="r")
        self.words = meta["words"]          # [surah, ayah, word, start, end], in spoken order

    def sample(self, rng: random.Random) -> tuple[np.ndarray, list[int], dict]:
        ws = self.words
        target = rng.uniform(3.0, 22.0)
        i0 = rng.randrange(len(ws))
        j = i0
        while j + 1 < len(ws) and ws[j + 1][4] - ws[i0][3] < target:
            j += 1
        a = (ws[i0 - 1][4] + ws[i0][3]) / 2 if i0 > 0 else max(0.0, ws[i0][3] - 0.3)
        b = (ws[j][4] + ws[j + 1][3]) / 2 if j + 1 < len(ws) else min(len(self.audio) / SR, ws[j][4] + 0.4)
        spoken = ws[i0:j + 1]
        words = corpus_words()
        labels = [t for s, ay, w, _, _ in spoken for t in tokenize_word(words[(s, ay)][w])]
        # a break: a restart (the next word is not the following canonical word) or a pause
        breaks = [i for i in range(len(spoken) - 1)
                  if (spoken[i + 1][0], spoken[i + 1][1], spoken[i + 1][2]) != (spoken[i][0], spoken[i][1], spoken[i][2] + 1)
                  and (spoken[i + 1][0], spoken[i + 1][1], spoken[i + 1][2]) != (spoken[i][0], spoken[i][1] + 1, 0)
                  or spoken[i + 1][3] - spoken[i][4] > 0.35]
        audio = np.asarray(self.audio[int(a * SR):int(b * SR)], np.float32) / 32768
        info = {"name": self.name, "repeat": None, "deleted": None, "creator": True,
                "spoken": [(s, ay, w) for s, ay, w, _, _ in spoken], "breaks": breaks}
        return audio, labels, info


def load_creators() -> list[CreatorRecitation]:
    return [CreatorRecitation(p) for p in sorted(CREATOR_CACHE.glob("*.json"))]
