"""Bounded echo processing for 16 kHz recognition only."""
from __future__ import annotations

import numpy as np


def _delay(audio: np.ndarray) -> int | None:
    # A copy at delay d and gain g gives log power spectrum coefficients
    # g at d and -g**2/2 at 2d. Require both and the same sample delay in
    # independent parts of the clip. Re-singing a word does not do this.
    size = 64000
    if len(audio) < 2 * size:
        return None
    from scipy.fft import irfft, rfft

    windows = np.lib.stride_tricks.sliding_window_view(audio, size)[::size // 2]
    rows = windows[np.linspace(0, len(windows) - 1, min(len(windows), 11), dtype=int)]
    mag = np.abs(rfft(rows * np.hanning(size).astype(np.float32)))
    floor = mag.max(axis=1, keepdims=True) * 1e-5 + 1e-12
    cep = irfft(2 * np.log(np.maximum(mag, floor)))
    peaks = np.median(cep[:, 1280:12800], axis=0)  # 80–800 ms, well beyond voice pitch
    i = int(peaks.argmax())
    k = i + 1280
    if peaks[i] >= .22 and np.mean(cep[:, k] > .15) >= .75 and np.median(cep[:, 2*k]) < -.018:
        return k
    return None


def remove(audio: np.ndarray, k: int, gain: float) -> np.ndarray:
    # y[t] = x[t] - g*y[t-k]. The direct signal keeps its original sample index.
    clean = audio.copy()
    for start in range(k, len(clean), k):
        block = clean[start:start + k]
        block -= gain * clean[start - k:start - k + len(block)]
    return clean


def estimate(audio: np.ndarray) -> tuple[int, float] | None:
    k = _delay(audio)
    if k is None:
        return None
    from scipy.optimize import minimize_scalar

    # A delayed copy fills quiet intervals. Minimize absolute differences
    # after inversion so loud vowels don't dominate the fit. Reject boundary
    # solutions and weak improvements rather than guessing a gain.
    x = np.diff(audio)

    def loss(gain):
        return float(np.abs(remove(x, k, gain)).mean())

    fit = minimize_scalar(loss, bounds=(.25, .9), method="bounded", options={"xatol": .0002, "maxiter": 24})
    if not (fit.success and .28 < fit.x < .88 and fit.fun < .95 * np.abs(x).mean()):
        return None
    return k, round(float(fit.x), 4)


def suppress_late(audio: np.ndarray) -> np.ndarray:
    """Reduce lingering energy for a second reading, without shifting samples."""
    from scipy.signal import istft, lfilter, stft

    # 32 ms windows, 8 ms hop. Estimate the older energy in each frequency
    # band from frames at least 64 ms back. Cap attenuation at about 11 dB.
    params = dict(fs=16000, nperseg=512, noverlap=384)
    spectrum = stft(audio, **params)[2]
    power = np.abs(spectrum) ** 2
    late = lfilter(np.array([.08], np.float32), np.array([1, -.92], np.float32), power[:, :-8], axis=1)
    gain = np.sqrt(np.clip(1 - .9 * late / (power[:, 8:] + 1.e-10), .08, 1))
    spectrum[:, 8:] *= gain
    return istft(spectrum, **params)[1][:len(audio)]
