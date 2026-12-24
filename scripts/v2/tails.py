#!/usr/bin/env python3
"""Acoustic word tails: where the last audible energy of a word ends.

CTC emits a word as a short spike, usually before its elongated vowel (madd)
has finished, so the spike says nothing about when the voice stops. The tail is
read from the 10 ms level envelope instead: starting at the word's last
emission, the voice continues while the level stays above a threshold set
between the clip's noise floor and the word's own loudness; dips shorter than
`bridge` (stops, breathy decay) do not end it. The tail never runs past the
next word's onset.
"""
from __future__ import annotations

import numpy as np

HOP = 0.01


def noise_floor(env: np.ndarray) -> float:
    return float(np.percentile(env, 5))


def tail_end(env: np.ndarray, emit_end: float, limit: float, *, voice: np.ndarray | None = None,
             floor: float | None = None, rel_db: float = 40.0, above_floor_db: float = 6.0,
             bridge: float = 0.2, voice_min: float = 0.4, voice_floor_db: float = 3.0) -> float:
    """Seconds where the voice that carries a word's last emission falls silent.

    `env` is a level envelope (dB per 10 ms, ideally `speech_envelope`), `voice`
    the optional periodicity track (`voicing`): a frame still belongs to the
    tail when its level is clearly above both the noise floor and the word's
    loudness minus `rel_db`, or when it is periodic and above the floor."""
    if env is None or not len(env):
        return emit_end
    floor = noise_floor(env) if floor is None else floor
    i0 = min(len(env) - 1, max(0, int(emit_end / HOP)))
    stop = min(len(env), max(i0 + 1, int(limit / HOP)))
    peak = float(env[max(0, i0 - 30):i0 + 3].max())
    threshold = max(floor + above_floor_db, peak - rel_db)
    gap_frames = int(bridge / HOP)
    last_voiced, i = i0, i0
    while i < stop:
        periodic = voice is not None and i < len(voice) and voice[i] > voice_min and env[i] > floor + voice_floor_db
        if env[i] > threshold or periodic:
            last_voiced = i
        elif i - last_voiced > gap_frames:
            break
        i += 1
    return min(limit, (last_voiced + 1) * HOP)


def speech_envelope(audio: np.ndarray, sr: int = 16000) -> np.ndarray:
    """Per-10 ms level (dB) of energy above the clip's stationary noise spectrum.

    Broadband RMS is dominated by background noise at low SNR, so a decaying
    elongated vowel sinks into it. Subtracting each frequency bin's noise level
    (its 10th percentile over the clip) keeps the voice's harmonics visible."""
    hop, win = int(sr * HOP), int(sr * 0.032)
    n = max(1, (len(audio) - win) // hop + 1)
    idx = np.arange(win)[None] + hop * np.arange(n)[:, None]
    frames = np.pad(audio, (0, max(0, idx.max() + 1 - len(audio))))[idx] * np.hanning(win)
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    band = power[:, int(80 * win / sr):int(4000 * win / sr)]
    noise = np.percentile(band, 10, axis=0)
    excess = np.maximum(band - 2.0 * noise, 0).sum(1)
    env = 10 * np.log10(excess + 1e-10)
    pad = len(audio) // hop - len(env)
    return np.concatenate([env, np.full(max(0, pad), env[-1] if len(env) else -100.0)])


def voicing(audio: np.ndarray, sr: int = 16000) -> np.ndarray:
    """Per-10 ms periodicity (0..1): the normalised autocorrelation peak at
    pitch lags 70-400 Hz. A sustained vowel stays periodic under stationary
    noise that hides it in level measures."""
    hop, win = int(sr * HOP), int(sr * 0.04)
    n = max(1, (len(audio) - win) // hop + 1)
    idx = np.arange(win)[None] + hop * np.arange(n)[:, None]
    frames = np.pad(audio, (0, max(0, idx.max() + 1 - len(audio))))[idx]
    frames = frames - frames.mean(1, keepdims=True)
    spec = np.fft.rfft(frames * np.hanning(win), n=2 * win, axis=1)
    ac = np.fft.irfft(np.abs(spec) ** 2, axis=1)[:, :win]
    lo, hi = int(sr / 400), int(sr / 70)
    # normalise by the window's own autocorrelation so a perfect tone scores ~1
    w_ac = np.correlate(np.hanning(win), np.hanning(win), "full")[win - 1:win - 1 + win]
    ratio = ac[:, lo:hi] / (ac[:, :1] * (w_ac[lo:hi] / w_ac[0]) + 1e-12)
    out = ratio.max(1)
    pad = len(audio) // hop - len(out)
    return np.clip(np.concatenate([out, np.zeros(max(0, pad))]), 0, 1)
