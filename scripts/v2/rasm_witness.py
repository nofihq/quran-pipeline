"""Third witness for words the phoneme model could not prove: quran-asr-small
(Abdou/quran-asr-small @89fa27a5, MIT; 33M Zipformer-CTC trained with low-pass,
noise, reverb and phone recordings; bare Uthmani letters, 40 ms frames).

A word is confirmed only when it has at least MIN_LETTERS letters and the model's
best reading of [start-PAD, end+PAD] already contains it as a whole word: forcing the
word's letters, with a word separator (or only silence up to the window edge) on each
side, costs at most MAX_COST nats against the free best path. Under the qpw2v
agreement (AGREE_MARGIN) the letters may be part of a longer heard word: fused short
words (wasl) carry no separator, and the agreement alone passed 0 of 125 deleted words.
The matched letters must not lie inside another shown word, and one heard word
confirms one claim.

Measured 14 Dec 2026 on the witness study (r21 decodes): 0 of 105 deleted words of
3+ letters confirmed (the nearest lay between -3 and -1), 12 of the 84 real words
the letter and qpw2v witnesses missed were confirmed. Two-letter words are not
judged alone: 5 deleted ones scored ~0 (فى, إن, هم, من are found in any neighbour);
they need the qpw2v witness to agree (AGREE_MARGIN).
It is not a veto: it misses many real words the other witnesses hear.
"""
from __future__ import annotations

import hashlib
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models/quran-asr-small/model.onnx"
MODEL_SHA256 = "d1afdf13c1d249021358d03f169dd8e16392b297521366cf7488f443e7cd3f7e"
MODEL_ID = "Abdou/quran-asr-small@89fa27a5f643"
MIN_LETTERS = 3
MAX_COST = 1.0
PAD = 0.3
# Agreement: a word of any length (the short ones included) is confirmed when this
# model reads it (cost >= -MAX_COST) and the qpw2v phoneme witness gives it at least
# AGREE_MARGIN. On the witness study the two fail on different deleted words: the
# deleted words this model reads have qpw2v <= 7.7, and every deleted word with qpw2v
# >= 10 costs <= -12 here. 0 of 125 deleted words pass the pair; 14 of the 72 real
# words the other rules missed do (mostly إن, أن, في, هو, أم).
AGREE_MARGIN = 15.0

LETTERS = "ءابتثجحخدذرزسشصضطظعغفقكلمنهوي"
TOKEN = {c: i + 1 for i, c in enumerate(LETTERS)}       # 0 is the blank, 30 the word separator
SEP = 30
# Two unpadded 3x3 stride-2 convolutions over 10 ms fbank frames: output frame i sees
# fbank frames 4i..4i+6, centred on 4i+3, whose window is centred 5 ms after its start.
FRAME, ORIGIN = 0.04, 0.035
FOLD = {"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ٲ": "ا", "ٳ": "ا", "ى": "ي", "ئ": "ي", "ؤ": "و", "ة": "ه"}


def _mark(c: str) -> bool:
    o = ord(c)
    return 0x064B <= o <= 0x065F or o == 0x0670 or 0x06D6 <= o <= 0x06ED or o in (0x0640, 0x200F, 0x06DE)


def letters(word: str) -> list[int]:
    """The model's label sequence for one Uthmani word (its own normalisation)."""
    return [TOKEN[c] for c in (FOLD.get(c, c) for c in word if not _mark(c)) if c in TOKEN]


@lru_cache(None)
def _session():
    import onnxruntime as ort
    digest = hashlib.sha256(MODEL.read_bytes()).hexdigest()
    if digest != MODEL_SHA256:
        raise RuntimeError(f"{MODEL}: sha256 {digest[:12]} is not the pinned {MODEL_SHA256[:12]}")
    sess = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
    return sess, sess.get_providers()[0]


def device() -> str:
    return _session()[1]


def _mel(f: float) -> float:
    return 1127.0 * math.log(1.0 + f / 700.0)


@lru_cache(None)
def _banks() -> np.ndarray:
    """80 mel bins 20-7600 Hz over a 512-point FFT (Kaldi, as the model was trained)."""
    lo, hi = _mel(20.0), _mel(7600.0)
    d = (hi - lo) / 81
    m = np.array([_mel(16000 / 512 * i) for i in range(256)])
    banks = np.zeros((80, 256))
    for k in range(80):
        left, centre, right = lo + k * d, lo + (k + 1) * d, lo + (k + 2) * d
        up, down = (m > left) & (m <= centre), (m > centre) & (m < right)
        banks[k, up] = (m[up] - left) / (centre - left)
        banks[k, down] = (right - m[down]) / (right - centre)
    return banks.astype(np.float32)


def fbank(audio: np.ndarray) -> np.ndarray:
    """Kaldi fbank: 25 ms povey window, 10 ms shift, DC removal, pre-emphasis 0.97,
    edges reflected (snip_edges false), no dither; samples in [-1, 1]."""
    n = len(audio)
    t = (n + 80) // 160
    idx = np.arange(t)[:, None] * 160 + 80 - 200 + np.arange(400)[None, :]
    idx = np.where(idx < 0, -idx - 1, idx)
    idx = np.clip(np.where(idx >= n, 2 * n - 1 - idx, idx), 0, n - 1)
    fr = audio.astype(np.float32)[idx]
    fr = fr - fr.mean(1, keepdims=True)
    fr = np.concatenate([fr[:, :1] * (1 - 0.97), fr[:, 1:] - 0.97 * fr[:, :-1]], 1)
    window = np.power(0.5 - 0.5 * np.cos(2 * np.pi * np.arange(400) / 399), 0.85).astype(np.float32)
    spec = np.fft.rfft(fr * window, n=512)
    power = (spec.real ** 2 + spec.imag ** 2)[:, :256].astype(np.float32)
    return np.log(np.maximum(power @ _banks().T, np.finfo(np.float32).eps)).astype(np.float32)


def frames_out(n_fbank: int) -> int:
    return ((n_fbank - 3) // 2 + 1 - 3) // 2 + 1


def frame_time(i: float) -> float:
    return FRAME * i + ORIGIN


def logprobs(audio: np.ndarray) -> tuple[np.ndarray, float]:
    sess, _ = _session()
    feats = fbank(audio)[None]
    lp, n = sess.run(None, {"x": feats, "x_lens": np.array([feats.shape[1]], np.int64)})
    lp = lp[0][:int(n[0])]
    if not len(lp) or not np.isfinite(lp).all():
        raise RuntimeError("quran-asr-small: no or non-finite log-probabilities")
    if len(lp) != frames_out(feats.shape[1]):
        raise RuntimeError(f"quran-asr-small: {len(lp)} frames, the fixed 40 ms grid gives "
                           f"{frames_out(feats.shape[1])}")
    return lp, FRAME


def forced(lp: np.ndarray, seq: list[int], open_start: bool = True, open_end: bool = True,
           whole: bool = True) -> tuple[float, int, int]:
    """Best CTC path through lp that reads seq as one whole word, minus the free best path,
    and the first and last frame of its letters. Before the word the last non-blank label
    is the separator (or, with open_start, there is none since the window start); after it
    the next one is the separator (or, with open_end, there is none up to the window end).
    Labels elsewhere are free. Cost 0: the model's own best reading has that word.
    whole=False drops both boundary conditions (seq may be part of a longer word)."""
    T, NEG = len(lp), -1e18
    if not seq or not T:
        return -math.inf, -1, -1
    best, blank, sep = lp.max(1), lp[:, 0], lp[:, SEP]
    states = []
    for i, c in enumerate(seq):
        states += ([0] if i else []) + [c]
    n = len(states)
    skip = [s >= 2 and states[s] != states[s - 2] for s in range(n)]
    free, ready = 0.0, (0.0 if open_start else NEG)
    alpha, first = np.full(n, NEG), np.full(n, -1)
    wait = after = (NEG, -1, -1)                       # (score, first, last letter frame)
    for t in range(T):
        nal, nfi = alpha.copy(), first.copy()
        for s in range(n - 1, 0, -1):
            if alpha[s - 1] > nal[s]:
                nal[s], nfi[s] = alpha[s - 1], first[s - 1]
            if skip[s] and alpha[s - 2] > nal[s]:
                nal[s], nfi[s] = alpha[s - 2], first[s - 2]
        if ready > nal[0]:
            nal[0], nfi[0] = ready, t
        nal += lp[t, states]
        ended = (alpha[-1], first[-1], t - 1)          # last letter at t-1, leaving it now
        stop = max(wait, ended, key=lambda x: x[0])
        after = max((after[0] + best[t], after[1], after[2]),
                    (stop[0] + (sep[t] if whole else best[t]), stop[1], stop[2]), key=lambda x: x[0])
        wait = (stop[0] + blank[t], stop[1], stop[2])
        ready = max(ready + blank[t], ready + sep[t], free + sep[t])
        free += best[t]
        if not whole:
            ready = max(ready, free)
        alpha, first = nal, nfi
    ends = [after, (alpha[-1], first[-1], T - 1)] + ([wait] if open_end else [])
    score, a, b = max(ends, key=lambda x: x[0])
    if score < NEG / 2:
        return -math.inf, -1, -1
    return float(score - best.sum()), int(a), int(b)


def forced_cost(lp: np.ndarray, seq: list[int]) -> float:
    return forced(lp, seq)[0]


def _window(lo: float, hi: float, total: int) -> tuple[int, int]:
    """Frames whose centre lies in [lo, hi]."""
    return max(0, math.ceil((lo - ORIGIN) / FRAME)), min(total, math.floor((hi - ORIGIN) / FRAME) + 1)


def confirm(audio: np.ndarray, words: list[dict], text_of, second: list[float] | None = None,
            shown: list[dict] | None = None) -> tuple[list[dict], dict]:
    """(words still unproven, receipt). `text_of(key, modelWord)` gives the Uthmani word;
    `second` the qpw2v margins of `words` in order (None: not available); `shown` every
    occurrence on screen (the claims included), so a claim cannot borrow a heard word
    that belongs to another occurrence."""
    lp, _ = logprobs(audio)
    shown = [o for o in (shown or []) if o.get("end", 0) > o.get("start", 0)]
    taken: list[tuple[float, float]] = []                 # spans already confirming a claim
    still, judged = [], []
    for n, w in enumerate(words):
        seq = letters(text_of(w["key"], w["modelWord"]) or "")
        lo, hi = w["start"] - PAD, w["end"] + PAD
        q = second[n] if second is not None else None
        # Alone this model must read the whole word; under the qpw2v agreement a short
        # word fused with its neighbour (wasl: «يَحْسَبُ أَنَّ») may be part of a longer one.
        whole = not (q is not None and q >= AGREE_MARGIN)
        cost, span, note = -math.inf, None, None
        for _ in range(2):
            a, b = _window(lo, hi, len(lp))
            if not seq or b <= a:
                cost, span = -math.inf, None
                break
            cost, f0, f1 = forced(lp[a:b], seq, lo == w["start"] - PAD, hi == w["end"] + PAD, whole)
            if not math.isfinite(cost):
                span = None
                break
            span = (frame_time(a + f0) - FRAME / 2, frame_time(a + f1) + FRAME / 2)
            mid = (span[0] + span[1]) / 2
            other = next((o for o in shown if o is not w and o["start"] < mid < o["end"]
                          and not w["start"] <= mid <= w["end"]), None)
            if other is None:
                break
            # The best match lies in another shown word: look again on the claim's own side
            # of it, with a separator required at the cut.
            note = f"{other['key']}:{other['modelWord']}"
            if (w["start"] + w["end"]) / 2 < other["start"]:
                hi = min(hi, other["start"])
            else:
                lo = max(lo, other["end"])
            cost, span = -math.inf, None
        if span is not None and any(span[0] < e and s < span[1] for s, e in taken):
            cost, span, note = -math.inf, None, "heard word already confirms another claim"
        reads = cost >= -MAX_COST
        by = ("rasm+qpw2v" if reads and not whole else
              "rasm" if reads and len(seq) >= MIN_LETTERS else None)
        if by is not None:
            taken.append(span)
        judged.append({"key": w["key"], "modelWord": w["modelWord"], "letters": len(seq),
                       "cost": round(cost, 2) if math.isfinite(cost) else None,
                       "heard": [round(x, 2) for x in span] if span else None,
                       "wholeWord": whole, **({"conflict": note} if note else {}), "confirmedBy": by})
        if by is None:
            still.append(w)
    return still, {"model": MODEL_ID, "device": device(), "maxCost": MAX_COST, "minLetters": MIN_LETTERS,
                   "agreeMargin": AGREE_MARGIN, "judged": judged}
