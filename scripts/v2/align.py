#!/usr/bin/env python3
"""Subtitle engine v2 core: passage search + repeat-aware CTC alignment.

One global optimisation replaces per-case rules:
  1. The pinned Tilawa FastConformer CTC model (ONNX, raw 16 kHz input) gives
     per-frame log-probabilities over a mixed vocabulary of diacritised and
     plain Arabic pieces.
  2. Pieces are collapsed into classes by their normalised letters, so the
     search does not depend on how the model spells vowels. Pieces with no
     letters (bare vowel marks, the word marker) join the blank class.
  3. The greedy transcript votes for a region of the Quran (diagonal voting
     over word bigrams).
  4. A Viterbi search over the region's canonical *letters* finds the best
     path with explicit, penalised moves: start at any word (clipped head),
     stop after any word (clipped tail), jump back to an earlier word start
     (repeat or restart), skip a canonical letter the model did not emit,
     insert a piece the text does not contain, and garbage before/after.
  5. Model words are mapped to display-corpus words letter by letter.

Output: spoken word occurrences in display-corpus indices with timing and
per-word posterior confidence. No clip-specific rule or timestamp is used.

  .venv/bin/python scripts/v2/align.py INPUT [--json out.json]
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import subprocess
import time
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models/tilawa-v0.2.0"
CORPUS = ROOT / "models/quran-corpus/quran-uthmani-saheeh-international.json"
BLANK = 1024
NEG = -1e18
# Path penalties in nats. Each prices one explicit structural move against the
# acoustic evidence; none is tied to a clip.
P_START = -4.0      # begin at a word that is not the region's first (clipped head)
P_END = -4.0        # end after a word that is not the region's last (clipped tail)
P_REPEAT = -8.0     # jump back to an earlier word start
P_EARLIER = 1e-6    # ...of the ayah before. Only breaks a tie: 101:3 said twice ends in the words of
                    # 101:2, and is not 101:3 broken off for 101:2
P_DEL = -2.5        # canonical letter with no emitted piece
P_INS = -4.0        # emitted piece with no canonical letters
GARBAGE = -2.5      # per-frame score of non-recitation audio before/after
# Waqf/ibtida' prior: a reciter who goes back restarts at a proper beginning
# (an ayah start or the word after a permitted stop mark) more often than at an
# arbitrary word. Soft bonus on the repeat move only; acoustics still decide.
IBTIDA_BONUS = 1.0
# Fixed non-ayah formulas a reciter may say around the passage, in the model's
# spelling (as 16:98 and 1:1 spell them). They are optional lattice segments:
# isti'adha/basmala only before the passage, the closing only after it. Their
# words never receive a surah/ayah ID (keys "formula:..."), so they cannot
# change which passage was recognised; they only stop formula audio from being
# forced onto ayah words. Display text and English: present.FORMULAS.
# A prayer recording may open with the imam's takbir before the passage or close
# with the takbir that follows it (the same words, one key on each side).
FORMULAS_BEFORE = {"formula:takbir": "الله اكبر".split(),
                   "formula:istiadhah": "اعوذ بالله من الشيطن الرجيم".split(),
                   "formula:bismillah": "بسم الله الرحمن الرحيم".split()}
FORMULAS_AFTER = {"formula:closing": "صدق الله العظيم".split(),
                  "formula:takbir_end": "الله اكبر".split(),
                  "formula:amin": "امين".split()}
# A closing formula said only right after one ayah: «آمين» after al-Fatiha. A
# lattice has it only when that ayah is in the region, and it can only be
# entered from that ayah's last word (never a free exit after any ayah).
FORMULA_AFTER_AYAH = {"formula:amin": "1:7"}


def formulas_before(keys) -> list[str]:
    return [k for k in FORMULAS_BEFORE if not (k == "formula:bismillah" and "1:1" in keys)]


def formulas_after(keys) -> list[str]:
    return [k for k in FORMULAS_AFTER if FORMULA_AFTER_AYAH.get(k, keys[-1] if keys else None) in keys]
# Formulas that sit only next to a whole ayah: the takbir before an ayah's first
# word or after its last word, never inside an ayah, so ayah text that sounds
# like it (29:45 «وَلَذِكْرُ ٱللَّهِ أَكْبَرُ») cannot be taken for one at a cut.
FORMULA_AYAH_EDGE = {"formula:takbir", "formula:takbir_end"}


def is_formula(key: str) -> bool:
    return key.startswith("formula:")


STOP_MARKS = set("ۖۗۘۚۛۜ")  # sili, qili, lazim, jaiz, mu'anaqa, saktah (not ۙ "do not stop")

_DIAC = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭـ﻿]")


BASMALA = ["بسم", "الله", "الرحمن", "الرحيم"]


def _strip_basmala(key: str, tokens: list[str]) -> list[str]:
    """The model's text prefixes the basmala to ayah 1 of 112 surahs. It is not
    part of those ayahs (the display corpus has no such words), so it is removed
    here and recognised as the optional formula segment instead. 1:1 (the
    basmala as an ayah) and 27:30 (basmala inside the ayah) keep it."""
    if key.endswith(":1") and key != "1:1" and len(tokens) > 4 and [norm(t) for t in tokens[:4]] == BASMALA:
        return tokens[4:]
    return tokens


def norm(text: str) -> str:
    text = _DIAC.sub("", text)
    for a, b in (("أ", "ا"), ("إ", "ا"), ("آ", "ا"), ("ٱ", "ا"), ("ؤ", "و"), ("ئ", "ي"), ("ء", ""),
                 ("ة", "ه"), ("ى", "ي")):
        text = text.replace(a, b)
    return text


@lru_cache(None)
def assets():
    vocab = {int(k): v for k, v in json.loads((MODEL / "vocab.json").read_text(encoding="utf-8")).items()}
    model_text = {f"{x['surah']}:{x['ayah']}": _strip_basmala(f"{x['surah']}:{x['ayah']}", _clean_tokens(x))
                  for x in json.loads((MODEL / "quran.json").read_text(encoding="utf-8"))}
    corpus = {v["verseKey"]: v for v in json.loads(CORPUS.read_text(encoding="utf-8"))["verses"]}
    order = list(model_text)
    stream = [(key, i, norm(w)) for key in order for i, w in enumerate(model_text[key])]
    bigrams = defaultdict(list)
    for p in range(len(stream) - 1):
        bigrams[(stream[p][2], stream[p + 1][2])].append(p)
    model_text.update(FORMULAS_BEFORE)   # after order/stream: never a region candidate
    model_text.update(FORMULAS_AFTER)
    return vocab, model_text, corpus, order, stream, bigrams


@lru_cache(None)
def ibtida_points() -> dict[str, list[bool]]:
    """Per model word: True where a recitation may properly (re)start - the
    ayah's first word, or a word after a permitted stop mark."""
    out = {}
    for x in json.loads((MODEL / "quran.json").read_text(encoding="utf-8")):
        key = f"{x['surah']}:{x['ayah']}"
        tokens = x["text_uthmani"].replace("\ufeff", "").split()
        if len(_strip_basmala(key, _clean_tokens(x))) < len(_clean_tokens(x)):
            tokens = tokens[4:]
        flags, after_stop = [], True
        for tok in tokens:
            if all(ch in STOP_MARKS or ch == "ۙ" for ch in tok):
                after_stop = after_stop or any(ch in STOP_MARKS for ch in tok)
                continue
            flags.append(after_stop)
            after_stop = any(ch in STOP_MARKS for ch in tok)
        out[key] = flags
    return out


@lru_cache(None)
def _uthmani_words() -> dict[str, list[str]]:
    out = {}
    for x in json.loads((MODEL / "quran.json").read_text(encoding="utf-8")):
        key = f"{x['surah']}:{x['ayah']}"
        tokens = [t for t in x["text_uthmani"].replace("﻿", "").split()
                  if not all(ch in STOP_MARKS or ch == "ۙ" for ch in t)]
        if len(_strip_basmala(key, _clean_tokens(x))) < len(_clean_tokens(x)):
            tokens = tokens[4:]
        out[key] = tokens
    return out


@lru_cache(None)
def dagger_alefs(key: str) -> tuple[tuple[int, ...], ...]:
    """Per model word: letter offsets (in norm() letters) where the Uthmani
    spelling has a superscript alef (U+0670), i.e. a long ā not written as a
    letter. Words whose Uthmani and model letters disagree get none."""
    model = assets()[1].get(key, [])
    uthmani = _uthmani_words().get(key, [])
    if len(uthmani) != len(model):
        return tuple(() for _ in model)
    out = []
    for tok, word in zip(uthmani, model):
        if norm(tok) != norm(word):
            out.append(())
            continue
        out.append(tuple(len(norm(tok[:i])) for i, ch in enumerate(tok) if ch == "ٰ"))
    return tuple(out)


def _clean_tokens(x: dict) -> list[str]:
    return x["text_clean"].replace("﻿", "").split()


@lru_cache(None)
def classes():
    """Collapse vocabulary ids into letter classes; letterless pieces join blank (class 0)."""
    vocab = assets()[0]
    keys, member, index = [], np.zeros(len(vocab), np.int64), {}
    for i in range(len(vocab)):
        piece = vocab[i]
        letters = norm(piece.replace("▁", ""))
        if i == BLANK or not re.fullmatch(r"[ء-ي]+", letters or "-"):
            continue
        key = letters  # the word marker is emitted inconsistently (fused or as its own piece)
        if key not in index:
            index[key] = len(keys) + 1
            keys.append(key)
        member[i] = index[key]
    return keys, member, index


@lru_cache(None)
def session():
    import onnxruntime as ort
    return ort.InferenceSession(str(MODEL / "fastconformer_full_mixed.onnx"), providers=["CPUExecutionProvider"])


DECODE_TIMEOUT = 300   # seconds; a hung ffmpeg must not stall a worker
MAX_DECODE_SECONDS = 400  # decoding stops here; callers hold inputs past their own limit


def audio_offset(path: Path) -> float:
    """Seconds the first audio sample starts after the first video frame (0 when
    there is no video). The renderer keeps both streams on the container clock,
    so the subtitle clock must start at the video's first frame too."""
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,start_time",
                          "-of", "json", str(path)], check=True, capture_output=True, text=True, encoding="utf-8", errors="replace",
                         timeout=DECODE_TIMEOUT).stdout
    streams = json.loads(out).get("streams", [])
    start = lambda kind: [float(s["start_time"]) for s in streams
                          if s.get("codec_type") == kind and s.get("start_time") not in (None, "N/A")]
    audio, video = start("audio"), start("video")
    return max(0.0, audio[0] - min(video)) if audio and video else 0.0


def media_timeline(path: Path) -> dict:
    """Start and duration of the first audio and video streams (seconds). A video
    stream's duration falls back to its last packet when the container omits it."""
    run = subprocess.run(["ffprobe", "-v", "warning", "-show_entries",
                          "stream=codec_type,start_time,duration:format=duration",
                          "-of", "json", str(path)], check=True, capture_output=True, text=True, encoding="utf-8", errors="replace",
                         timeout=DECODE_TIMEOUT)
    num = lambda v: float(v) if v not in (None, "N/A") else None
    probe = json.loads(run.stdout)
    info = {}
    for st in probe.get("streams", []):
        kind = st.get("codec_type")
        if kind in ("audio", "video") and kind not in info:
            info[kind] = {"start": num(st.get("start_time")) or 0.0, "duration": num(st.get("duration"))}
    # Matroska and WebM declare no stream duration, only the container's: a damaged
    # file then shows as packets that end well before that declared length.
    total = num((probe.get("format") or {}).get("duration"))
    if "audio" in info and info["audio"]["duration"] is None and total is not None:
        pk = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "packet=pts_time,duration_time",
                             "-of", "csv=p=0", str(path)], check=True, capture_output=True, text=True, encoding="utf-8", errors="replace",
                            timeout=DECODE_TIMEOUT).stdout.split()
        ends = [sum(num(x) or 0.0 for x in line.split(",")[:2]) for line in pk if line]
        # the declared length counts from time zero (a stream offset is inside it);
        # only a negative start (codec priming) is rebased
        start = min(0.0, min(s["start"] for s in info.values()))
        info["container"] = {"duration": total, "end": (max(ends) - start) if ends else 0.0}
    if "audio" in info:   # a length estimated from the bitrate is not a declaration
        info["audio"]["estimated"] = "estimating duration from bitrate" in run.stderr.lower()
    if "video" in info and info["video"]["duration"] is None:
        pk = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                             "packet=pts_time,duration_time", "-of", "csv=p=0", str(path)], check=True,
                            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=DECODE_TIMEOUT).stdout.split()
        ends = [sum(num(x) or 0.0 for x in line.split(",")[:2]) for line in pk if line]
        info["video"]["duration"] = max(ends) - info["video"]["start"] if ends else None
    return info


def decode(path: Path, *, stereo: bool = False) -> np.ndarray:
    # aresample=async=1 follows the stream's timestamps: a gap inside the audio
    # becomes silence (as the muxed render plays it) instead of being closed up.
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:a:0", "-af", "aresample=async=1",
                          "-ac", "2" if stereo else "1", "-ar", "16000", "-t", str(MAX_DECODE_SECONDS), "-f", "f32le", "-"],
                         check=True, capture_output=True, timeout=DECODE_TIMEOUT).stdout
    audio = np.frombuffer(raw, np.float32).copy()
    if stereo:
        audio = audio.reshape(-1, 2)
    lead = audio_offset(path)
    if lead > MAX_DECODE_SECONDS:
        raise ValueError(f"the sound starts {lead:.0f} s after the picture")
    if lead > 0.02:                                  # audio track starts after the video
        pad = np.zeros((round(lead * 16000), *audio.shape[1:]), np.float32)
        audio = np.concatenate([pad, audio])
    return audio


ENV_HOP = 0.01
BRIDGE = 12          # 10 ms frames of sub-threshold level bridged inside a word
# A start moves back at most this far before the word's first emission. The energy walk
# cannot tell recitation from music, adhan or reverb in a pause (4 s of inserted adhan
# shown as the next word; 14:22 shown 3.2 s early on a real clip). On the
# construction-known onsets of words11+words12 (1,233 words, 15 Dec 2026) 0.4 s makes 26
# onsets better and 2 worse (by up to 0.34 s); 150 real clips: 99% of leads <= 0.54 s.
MAX_ONSET_LEAD = 0.4


def envelope(audio: np.ndarray) -> np.ndarray:
    """RMS level in dB per 10 ms."""
    hop = int(16000 * ENV_HOP)
    n = len(audio) // hop
    frames = audio[:n * hop].reshape(n, hop)
    return 20 * np.log10(np.sqrt((frames ** 2).mean(1)) + 1e-9)


def refine_onsets(occs: list[dict], env: np.ndarray) -> None:
    """Move each word start from its first CTC emission back to the start of the
    speech-energy run containing it, never before the previous word's last
    emission nor more than MAX_ONSET_LEAD before the first emission. CTC spikes
    land inside a word, so raw first emissions are late."""
    if env is None or not len(env):
        return
    speech = speech_mask(env)
    prev_end = 0.0
    for o in occs:
        first = int(o["start"] / ENV_HOP)
        floor = int(np.ceil(prev_end / ENV_HOP))
        i = min(first, len(speech) - 1)
        while i > floor:
            if speech[i - 1]:
                i -= 1
                continue
            # bridge a dip shorter than BRIDGE inside the word (stops, soft consonants)
            j = i - 1
            while j > floor and not speech[j - 1] and i - j < BRIDGE:
                j -= 1
            if j > floor and speech[j - 1] and i - j < BRIDGE:
                i = j
                continue
            break
        first_emit = o["start"]
        if i > floor or not speech[max(0, floor - 1)]:
            o["start"] = round(min(o["start"], i * ENV_HOP), 3)
        else:  # continuous speech from the previous word: split the unvoiced-free gap evenly
            o["start"] = round((prev_end + o["start"]) / 2, 3)
        # At alternate playback rates an emission can fall between envelope
        # samples. Rounding down must not borrow time from the previous word.
        o["start"] = round(max(prev_end, o["start"], first_emit - MAX_ONSET_LEAD), 3)
        prev_end = o["emitEnd"]


def posteriors(audio: np.ndarray) -> np.ndarray:
    out = session().run(None, {"audio_signal": audio[None], "length": np.array([len(audio)], np.int64)})[0]
    return out[0].astype(np.float64)


VIEWS = {"full": None, "w20": (20.0, 10.0), "w16": (16.0, 8.0), "w12": (12.0, 6.0), "w8": (8.0, 4.0)}
VIEW = "full"   # posterior view used by align(); see posteriors_view


def posteriors_chunked(audio: np.ndarray, frames: int, win: float, hop: float) -> np.ndarray:
    """Posteriors from overlapping windows. Full-context attention suppresses the
    first copy of a repeated passage, so the model must not see both copies at
    once. Consecutive windows hand over at the frame in their overlap where both
    are most confidently blank, so no word is emitted by both windows."""
    sr, n = 16000, len(audio)
    fps = frames / (n / sr)
    out = None
    prev_lp, prev_f0, cut = None, 0, 0
    a = 0
    while True:
        b = min(n, a + int(win * sr))
        lp = posteriors(audio[a:b])
        if out is None:
            out = np.zeros((frames, lp.shape[1]))
        f0 = int(round(a / sr * fps))
        if prev_lp is None:
            cut = 0
        else:
            lo, hi = f0, min(prev_f0 + prev_lp.shape[0], frames, f0 + lp.shape[0])
            if hi > lo:
                both = np.minimum(prev_lp[lo - prev_f0:hi - prev_f0, BLANK], lp[:hi - lo, BLANK])
                mid = (lo + hi) / 2
                bias = -0.02 * np.abs(np.arange(lo, hi) - mid)  # prefer the middle on ties
                cut = lo + int(np.argmax(both + bias))
            else:
                cut = lo
            out[cut:prev_f0 + prev_lp.shape[0]] = 0
        m = min(lp.shape[0], frames - f0)
        out[max(cut, f0):f0 + m] = lp[max(cut, f0) - f0:m]
        prev_lp, prev_f0 = lp, f0
        if b >= n:
            break
        a += int(hop * sr)
    return out


def posteriors_view(audio: np.ndarray, view: str = None) -> np.ndarray:
    """Named posterior view; "a+b" averages the probabilities of two views."""
    view = view or VIEW
    if "|" in view:  # per-frame max of probabilities, renormalised: any view may explain a frame
        parts = np.exp([posteriors_view(audio, v) for v in view.split("|")]).max(0)
        return np.log(parts / parts.sum(1, keepdims=True) + 1e-30)
    if "+" in view:
        parts = [posteriors_view(audio, v) for v in view.split("+")]
        return np.log(np.mean([np.exp(p) for p in parts], axis=0) + 1e-30)
    if view.startswith(("torch", "tw", "ft")):
        return torch_view(audio, view)
    full = posteriors(audio)
    if VIEWS[view] is None:
        return full
    return posteriors_chunked(audio, full.shape[0], *VIEWS[view])


def torch_view(audio: np.ndarray, view: str) -> np.ndarray:
    """Views from the PyTorch rebuild: "torch" (full attention), "twN" (self-attention
    limited to +-N encoder frames of 80 ms), "ft:NAME" (a fine-tuned checkpoint)."""
    import os
    import tilawa_torch as tt
    device = os.environ.get("QP_TORCH_DEVICE", "cuda")  # explicit; no silent fallback
    if view == "torch":
        return tt.logprobs(audio, device=device)
    if view.startswith("tw"):
        return tt.logprobs(audio, device=device, attn_window=int(view[2:]))
    if view.startswith("ft:"):  # ft:NAME or ft:NAME@WINDOW
        name, _, window = view[3:].partition("@")
        return tt.logprobs(audio, device=device, attn_window=int(window) if window else None, checkpoint=name)
    raise ValueError(view)


def class_logprobs(lp: np.ndarray) -> np.ndarray:
    keys, member, _ = classes()
    summed = np.zeros((len(keys) + 1, lp.shape[0]))
    np.add.at(summed, member, np.exp(lp).T)
    return np.log(np.maximum(summed.T, 1e-30))


def greedy_words(lp: np.ndarray) -> list[tuple[str, int, int]]:
    vocab = assets()[0]
    ids = lp.argmax(1)
    words, current, start, prev = [], "", 0, -1
    for t, i in enumerate(ids):
        if i != prev and i != BLANK:
            piece = vocab.get(int(i), "")
            if piece.startswith("▁"):
                if current:
                    words.append((norm(current), start, t))
                current, start = piece[1:], t
            else:
                current += piece
        prev = i
    if current:
        words.append((norm(current), start, len(ids)))
    return [w for w in words if w[0]]


def find_regions(words: list, candidates: int = 3, margin_ayahs: int = 1) -> list[list[str]]:
    """Diagonal voting: bigram hits agreeing on (mushaf position - transcript position).
    Returns up to `candidates` distinct regions, best vote first; the acoustic
    search then decides between them."""
    _, _, _, order, stream, bigrams = assets()
    votes, hits = defaultdict(float), []
    for i in range(len(words) - 1):
        positions = bigrams.get((words[i][0], words[i + 1][0]), ())
        if not positions or len(positions) > 300:
            continue
        weight = 1.0 / len(positions)
        for p in positions:
            hits.append((p, i))
            votes[(p - i) // 8] += weight
    if not hits:
        return []
    def smoothed(d):
        return votes[d] + 0.5 * (votes.get(d - 1, 0) + votes.get(d + 1, 0))
    regions = []
    for best in sorted(votes, key=smoothed, reverse=True):
        core = [p for p, i in hits if abs((p - i) // 8 - best) <= 1]
        surah = Counter(stream[p][0].split(":")[0] for p in core).most_common(1)[0][0]
        core = [p for p in core if stream[p][0].split(":")[0] == surah]
        lo, hi = min(core), max(core)
        near = [p for p, _ in hits if lo - 60 <= p <= hi + 60 and stream[p][0].split(":")[0] == surah]
        surah = int(surah)
        count = max(int(k.split(":")[1]) for k in order if k.startswith(f"{surah}:"))
        a0, a1 = (int(stream[x][0].split(":")[1]) for x in (min(near), max(near)))
        region = [f"{surah}:{a}" for a in range(max(1, a0 - margin_ayahs), min(count, a1 + margin_ayahs) + 1)]
        if not any(set(region) & set(r) for r in regions):
            regions.append(region)
        if len(regions) == candidates:
            break
    return regions


class Lattice:
    """Canonical letters of a region with every class arc that spells them."""

    def __init__(self, keys: list[str], formulas: bool = True):
        _, model_text, *_ = assets()
        before = formulas_before(keys) if formulas else []
        keys = before + list(keys) + (formulas_after(keys) if formulas else [])
        index = classes()[2]
        self.words, text = [], []   # words: (key, model word index, first boundary, end boundary)
        long_a = set()               # boundaries where the Uthmani text has a superscript alef
        for key in keys:
            marks = dagger_alefs(key)
            for w, word in enumerate(model_text[key]):
                letters = norm(word)
                long_a |= {len(text) + p for p in (marks[w] if w < len(marks) else ())}
                self.words.append((key, w, len(text), len(text) + len(letters)))
                text.extend(letters)
        self.C = len(text)
        arcs = set()
        for wi, (_, _, a, b) in enumerate(self.words):
            for s in range(a, b):
                for e in range(s + 1, min(b, s + 8) + 1):
                    # The model's vocabulary spells a superscript alef as a full
                    # alef (القيام for ٱلْقِيَٰمَة); accept that spelling there only.
                    inner = sorted(p for p in long_a if s <= p <= e and (a < p or p == s == a) and p <= b)
                    for mask in range(1 << len(inner)):
                        piece, prev = [], s
                        for bit, p in enumerate(inner):
                            if mask >> bit & 1:
                                piece += text[prev:p] + ["ا"]
                                prev = p
                        k = index.get("".join(piece + text[prev:e]))
                        if k:
                            arcs.add((e, s, k, wi))
        arcs = sorted(arcs)
        arr = np.array(arcs)
        self.end, self.start, self.cls, self.word = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
        self.A = len(arcs)
        self.groups = np.flatnonzero(np.r_[True, self.end[1:] != self.end[:-1]])
        self.sizes = np.diff(np.r_[self.groups, self.A])
        self.group_bound = self.end[self.groups]
        self.word_start = np.array([w[2] for w in self.words])
        self.word_end = np.array([w[3] for w in self.words])
        self.start_word = {int(b): i for i, b in enumerate(self.word_start)}
        points = ibtida_points()
        self.ibtida = np.array([w < len(points.get(k, ())) and points[k][w] for k, w, *_ in self.words])
        # 0 ayah word, 1 formula before the passage, 2 formula after it
        self.kind = np.array([0 if not is_formula(k) else 1 if k in FORMULAS_BEFORE else 2 for k, *_ in self.words])
        first = [i for i, (k, w, *_) in enumerate(self.words) if w == 0]
        last = [i for i in range(len(self.words)) if i + 1 == len(self.words) or self.words[i + 1][1] == 0]
        self.formula_first = np.array([i for i in first if self.kind[i]], int)
        self.before_last = np.array([i for i in last if self.kind[i] == 1], int)
        self.after_first = np.array([i for i in first if self.kind[i] == 2], int)
        self.after_last = np.array([i for i in last if self.kind[i] == 2], int)


def _best_two_by_end(lat: Lattice, arc: np.ndarray):
    """Best and second-best arc ending at each boundary: scores, arc indices, best class."""
    C1, idx, big = lat.C + 1, np.arange(lat.A), lat.A + 1
    out = []
    masked = arc
    for _ in range(2):
        m = np.maximum.reduceat(masked, lat.groups)
        first = np.minimum.reduceat(np.where(masked == np.repeat(m, lat.sizes), idx, big), lat.groups)
        score, which = np.full(C1, NEG), np.full(C1, -1)
        score[lat.group_bound], which[lat.group_bound] = m, first
        out.append((score, which))
        masked = masked.copy()
        masked[first] = NEG
    (s1, i1), (s2, i2) = out
    c1 = np.where(i1 >= 0, lat.cls[np.clip(i1, 0, lat.A - 1)], -1)
    return s1, i1, c1, s2, i2


def _closure(base: np.ndarray, cum: np.ndarray):
    """Unit skips: into[g] = max over h <= g of base[h] + cum[g] - cum[h], with
    origin h; cum[g] is the summed skip cost of units before boundary g."""
    g = np.arange(len(base))
    shifted = base - cum
    acc = np.maximum.accumulate(shifted)
    origin = np.maximum.accumulate(np.where(shifted >= acc, g, 0))
    return acc + cum, origin


def viterbi(cl: np.ndarray, lat: Lattice):
    """Repeat-aware Viterbi over a lattice of canonical units (Tilawa letters or
    muaalem phonemes). A lattice may override the path penalties (`params`) and
    the per-unit skip cost (`cum`)."""
    prm = getattr(lat, "params", {})
    P_START_, P_END_ = prm.get("P_START", P_START), prm.get("P_END", P_END)
    P_REPEAT_, P_INS_ = prm.get("P_REPEAT", P_REPEAT), prm.get("P_INS", P_INS)
    GARBAGE_, IBTIDA_ = prm.get("GARBAGE", GARBAGE), prm.get("IBTIDA_BONUS", IBTIDA_BONUS)
    # Clip cut inside a word: begin (from leading non-recitation) or end (at the
    # last frame) at a boundary inside an ayah word. None disables both.
    P_PARTIAL_ = prm.get("P_PARTIAL")
    cum = lat.cum if hasattr(lat, "cum") else np.arange(lat.C + 1) * P_DEL
    T, C1, W = cl.shape[0], lat.C + 1, len(lat.words)
    blank_em, any_em = cl[:, 0], cl[:, 1:getattr(lat, "emit_classes", cl.shape[1])].max(1)
    ayah = lat.kind == 0
    first_ayah, last_ayah = int(np.flatnonzero(ayah)[0]), int(np.flatnonzero(ayah)[-1])
    exit_pen = np.where(ayah, P_END_, NEG)
    exit_pen[[last_ayah, *lat.after_last]] = 0.0
    start_pen = np.where(ayah, P_START_, NEG)
    start_pen[[first_ayah, *[i for i in lat.formula_first if lat.kind[i] == 1]]] = 0.0
    start_pen[list(getattr(lat, "free_start", []))] = 0.0   # a closing formula that may open a clip
    if prm.get("FREE_AYAH_EDGES"):
        # The region's margin ayahs are a search window, not evidence: starting at
        # an ayah's first word or stopping after its last word is not a clipped edge.
        keys = [w[0] for w in lat.words]
        for i in np.flatnonzero(ayah):
            if i == 0 or keys[i - 1] != keys[i]:
                start_pen[i] = 0.0
            if i == len(keys) - 1 or keys[i + 1] != keys[i]:
                exit_pen[i] = 0.0
    ibtida_bonus = np.where(lat.ibtida, IBTIDA_, 0.0)
    # REPEAT_SCOPE: a repeat jumps back within its own ayah, or to the first word
    # of the previous ayah; never to an arbitrary word several ayahs back.
    scoped = bool(prm.get("REPEAT_SCOPE"))
    wkey = [w[0] for w in lat.words]
    ayah_starts = []
    if scoped:
        starts = [i for i in range(W) if ayah[i] and (i == 0 or wkey[i - 1] != wkey[i])]
        ayah_starts = [(a, b) for a, b in zip(starts, starts[1:]) if ayah[b] and ayah[b - 1]    # not across a formula
                       and wkey[a] not in prm.get("NO_RETURN", ())]
    clippable = ayah
    if prm.get("FORMULA_EDGES"):
        # A clip may also begin inside an opening formula (…ٱلشَّيْطَـٰنِ ٱلرَّجِيمِ).
        clippable = ayah | (lat.kind == 1)
        start_pen = np.where((lat.kind == 1) & (start_pen < 0.5 * NEG), P_START_, start_pen)
    # a formula bound to one ayah is entered only from that ayah's last word (-1: absent)
    ayah_first = ayah & np.array([i == 0 or wkey[i - 1] != wkey[i] for i in range(W)])
    ayah_last = ayah & np.array([i == W - 1 or wkey[i + 1] != wkey[i] for i in range(W)])
    after_from = {}     # closing formula word -> the ayah words it may follow (default: any)
    for k in getattr(lat, "after_first", []):
        need = FORMULA_AFTER_AYAH.get(wkey[k])
        if need:
            after_from[int(k)] = ayah_last & np.array([w == need for w in wkey])
        elif wkey[k] in FORMULA_AYAH_EDGE:
            after_from[int(k)] = ayah_last
    entry0 = np.full(C1, NEG)
    entry0[lat.word_start] = start_pen
    head_pen, tail_pen = np.full(C1, NEG), np.full(C1, NEG)
    if P_PARTIAL_ is not None:
        need = int(prm.get("PARTIAL_MIN_UNITS", 1))  # units that must be heard of a cut word
        for w in np.flatnonzero(clippable):
            a, b = lat.word_start[w], lat.word_end[w]
            head_pen[a + 1:max(a + 1, b - need + 1)] = start_pen[w] + P_PARTIAL_
            tail_pen[min(b, a + need):b] = exit_pen[w] + P_PARTIAL_
        entry0 = np.maximum(entry0, head_pen)
    into0, _ = _closure(entry0, cum)
    blank = into0 + blank_em[0]
    arc = into0[lat.start] + cl[0, lat.cls]
    ins = np.full(C1, NEG)
    g_pre, g_post = GARBAGE_, NEG
    arc_bp = np.zeros((T, lat.A), np.int8)        # 0 stay, 1 from boundary (A), 2 from boundary (B)
    ins_bp = np.zeros((T, C1), np.int8)           # 0 stay, 1 from boundary (A)
    base_type = np.zeros((T, 2, C1), np.int8)     # 0 blank, 1 arc, 2 insertion (before entries)
    base_arc = np.zeros((T, 2, C1), np.int32)
    entered = np.zeros((T, 2, C1), bool)
    entered_head = np.zeros((T, 2, C1), bool)    # entered mid-word from leading non-recitation
    origin = np.zeros((T, 2, C1), np.int32)
    entry_src = np.zeros((T, W), np.int32)        # -1 from pre-garbage, else source word
    post_src = np.full(T, -1, np.int32)
    rows = np.arange(C1)
    for t in range(1, T):
        s1, i1, c1, s2, i2 = _best_two_by_end(lat, arc)
        bases = []
        for v, (send, iend) in enumerate(((s1, i1), (s2, i2))):
            stack = np.stack([blank, send, ins])
            typ = stack.argmax(0)
            base_type[t, v], base_arc[t, v] = typ, iend
            bases.append(stack[typ, rows])
        ends = bases[0][lat.word_end]
        rends = np.where(ayah, ends, NEG)          # repeats jump between ayah words only
        suffix_arg = np.empty(W, np.int64)
        running = W - 1
        for w in range(W - 1, -1, -1):
            if scoped and w < W - 1 and wkey[w] != wkey[w + 1]:
                running = w                        # repeats stay inside one ayah...
            if rends[w] >= rends[running]:
                running = w
            suffix_arg[w] = running
        earlier = np.zeros(W)
        if scoped:                                 # ...or restart the ayah just before
            for w, nxt in ayah_starts:
                if rends[suffix_arg[nxt]] - P_EARLIER > rends[suffix_arg[w]]:
                    suffix_arg[w] = suffix_arg[nxt]
                    earlier[w] = P_EARLIER
        jump = np.where(ayah, rends[suffix_arg] - earlier + P_REPEAT_ + ibtida_bonus, NEG)
        pre = g_pre + start_pen
        entry = np.maximum(pre, jump)
        src = np.where(pre >= jump, -1, suffix_arg)
        for f in lat.before_last:                  # opening formula -> any ayah word
            f = int(f)
            to = ayah_first if wkey[f] in FORMULA_AYAH_EDGE else ayah
            via = np.where(to, ends[f] + start_pen, NEG)
            src = np.where(via > entry, f, src)
            entry = np.maximum(entry, via)
        for f, to in getattr(lat, "bridge", []):  # Āmīn in a prayer -> an ayah's first word
            via = np.where(to, ends[f], NEG)
            src = np.where(via > entry, f, src)
            entry = np.maximum(entry, via)
        if len(lat.after_first):                   # any ayah word -> closing formula
            exits_ayah = np.where(ayah, ends + exit_pen, NEG)
            r = int(np.argmax(exits_ayah))
            for k in lat.after_first:
                rk = r
                if int(k) in after_from:
                    allowed = np.where(after_from[int(k)], exits_ayah, NEG)
                    rk = int(np.argmax(allowed))
                    if allowed[rk] <= 0.5 * NEG:
                        continue
                if exits_ayah[rk] > entry[k]:
                    entry[k], src[k] = exits_ayah[rk], rk
        entry_src[t] = src
        intos = []
        for v in range(2):
            base = bases[v].copy()
            better = entry > base[lat.word_start]
            base[lat.word_start[better]] = entry[better]
            entered[t, v, lat.word_start[better]] = True
            if P_PARTIAL_ is not None:
                head = g_pre + head_pen
                inside = head > base
                base[inside] = head[inside]
                entered_head[t, v] = inside
            into, origin[t, v] = _closure(base, cum)
            intos.append(into)
        exits = ends + exit_pen
        j = int(exits.argmax())
        if exits[j] > g_post:
            g_post, post_src[t] = exits[j] + GARBAGE_, j
        else:
            g_post += GARBAGE_
        g_pre += GARBAGE_
        use_b = c1[lat.start] == lat.cls
        src = np.where(use_b, intos[1][lat.start], intos[0][lat.start])
        take = src > arc
        arc_bp[t] = np.where(take, np.where(use_b, 2, 1), 0)
        arc = np.where(take, src, arc) + cl[t, lat.cls]
        from_into = intos[0] + P_INS_
        ins_bp[t] = from_into > ins
        ins = np.maximum(ins, from_into) + any_em[t]
        blank = intos[0] + blank_em[t]
    s1, i1, *_ = _best_two_by_end(lat, arc)
    stack = np.stack([blank, s1, ins])
    final_type = stack.argmax(0)
    final_pen = tail_pen.copy()
    final_pen[lat.word_end] = np.maximum(final_pen[lat.word_end], exit_pen)
    finals = stack[final_type, rows] + final_pen
    g_end = int(finals.argmax())
    ctx = (lat, base_type, base_arc, entered, origin, entry_src, entered_head)
    states, t = [None] * T, T - 1
    if g_post >= finals[g_end]:
        total = g_post
        while t > 0 and post_src[t] < 0:
            t -= 1
        state = _base_state(t, 0, lat.word_end[post_src[t]], base_type, base_arc)
        t -= 1
    else:
        total, g = finals[g_end], g_end
        state = [("blank", g), ("arc", int(i1[g])), ("ins", g)][final_type[g]]
    while t >= 0 and state is not None:
        states[t] = state
        if t == 0:
            break
        kind, x = state
        if kind == "arc":
            state = ("arc", x) if arc_bp[t, x] == 0 else _into_state(t, arc_bp[t, x] - 1, lat.start[x], ctx)
        elif kind == "ins":
            state = ("ins", x) if ins_bp[t, x] == 0 else _into_state(t, 0, x, ctx)
        else:
            state = _into_state(t, 0, x, ctx)
        t -= 1
    return states, float(total)


def _base_state(t, v, g, base_type, base_arc):
    typ = base_type[t, v, g]
    return ("blank", int(g)) if typ == 0 else ("arc", int(base_arc[t, v, g])) if typ == 1 else ("ins", int(g))


def _into_state(t, v, g, ctx):
    """State at frame t-1 that fed boundary g at frame t (after letter skips and entries)."""
    lat, base_type, base_arc, entered, origin, entry_src, entered_head = ctx
    h = int(origin[t, v, g])
    if entered_head[t, v, h]:
        return None
    if entered[t, v, h]:
        src = int(entry_src[t, lat.start_word[h]])
        return None if src < 0 else _base_state(t, 0, lat.word_end[src], base_type, base_arc)
    return _base_state(t, v, h, base_type, base_arc)


def occurrences(states: list, lat: Lattice, cl: np.ndarray, frame: float) -> list[dict]:
    out, current = [], None
    for t, st in enumerate(states):
        if not st or st[0] != "arc":
            continue
        a = st[1]
        w, s, e = int(lat.word[a]), int(lat.start[a]), int(lat.end[a])
        if current is None or w != current["w"] or s < current["pos"]:
            current = {"w": w, "first": s, "pos": s, "last": e, "start": t, "end": t + 1, "p": []}
            out.append(current)
        current["pos"], current["last"], current["end"] = s, e, t + 1
        current["p"].append(float(np.exp(cl[t, lat.cls[a]])))
    result = []
    for o in out:
        key, mw, a, b = lat.words[o["w"]]
        result.append({"key": key, "modelWord": mw, "start": round(o["start"] * frame, 3),
                       "end": round(o["end"] * frame, 3), "emitEnd": round(o["end"] * frame, 3), "confidence": round(float(np.mean(o["p"])), 3),
                       "coverage": round((o["last"] - o["first"]) / max(1, b - a), 3)})
    return result


@lru_cache(None)
def model_to_corpus(key: str) -> tuple[tuple[int, ...], ...]:
    """Display-corpus words spoken by each model word of an ayah (letter alignment).

    The two texts split some words differently. A corpus word belongs to the
    model word owning most of its letters; a model word owning none maps to the
    corpus word holding most of its own letters."""
    _, model_text, corpus, *_ = assets()
    m = [norm(w) for w in model_text[key]]
    c = [norm(w["arabic"]).replace(" ", "") for w in corpus[key]["words"]]
    m_owner = [i for i, w in enumerate(m) for _ in w]
    c_owner = [i for i, w in enumerate(c) for _ in w]
    matcher = difflib.SequenceMatcher(a="".join(m), b="".join(c), autojunk=False)
    pairs = [(a + k, b + k) for a, b, n in matcher.get_matching_blocks() for k in range(n)]
    m_votes = [Counter() for _ in m]
    c_votes = [Counter() for _ in c]
    for i, j in pairs:
        m_votes[m_owner[i]][c_owner[j]] += 1
        c_votes[c_owner[j]][m_owner[i]] += 1
    owned = [[] for _ in m]
    for j, votes in enumerate(c_votes):
        if votes:
            owned[votes.most_common(1)[0][0]].append(j)
    result, last = [], 0
    for i, votes in enumerate(m_votes):
        words = owned[i] or ([votes.most_common(1)[0][0]] if votes else [last])
        last = words[-1]
        result.append(tuple(words))
    return tuple(result)


def to_corpus_words(occs: list[dict]) -> list[dict]:
    corpus = assets()[2]
    out = []
    for o in occs:
        if is_formula(o["key"]):                   # formula words keep their own indices
            out.append({"key": o["key"], "word": o["modelWord"], "modelWord": o["modelWord"], "start": o["start"],
                        "end": o["end"], "confidence": o["confidence"], "coverage": o["coverage"]})
            continue
        targets = model_to_corpus(o["key"])[o["modelWord"]]
        sizes = [max(1, len(norm(corpus[o["key"]]["words"][j]["arabic"]))) for j in targets]
        span, cursor = o["end"] - o["start"], o["start"]
        for j, size in zip(targets, sizes):
            end = round(cursor + span * size / sum(sizes), 3)
            prev = out[-1] if out else None
            # Two model words spelling one corpus word continue it; the same model
            # word again is a spoken repeat and stays a separate occurrence.
            if (prev and prev["key"] == o["key"] and prev["word"] == j and prev["modelWord"] != o["modelWord"]
                    and cursor - prev["end"] < 0.5):
                prev["end"] = end
                prev["confidence"] = min(prev["confidence"], o["confidence"])
            else:
                out.append({"key": o["key"], "word": j, "modelWord": o["modelWord"], "start": round(cursor, 3), "end": end,
                            "confidence": o["confidence"], "coverage": o["coverage"]})
            cursor = end
    return out


def speech_mask(env: np.ndarray) -> np.ndarray:
    loud, floor_db = np.percentile(env, 95), np.percentile(env, 10)
    return env > max(loud - 30, floor_db + 0.5 * (loud - floor_db))


def unexplained_speech(occs: list[dict], env: np.ndarray, min_len: float = 1.0, pad: float = 0.3) -> list[tuple]:
    """Runs of clear speech that no aligned word covers (seconds)."""
    if env is None or not len(env):
        return []
    voiced = speech_mask(env)
    speech = voiced.copy()
    for o in occs:
        speech[max(0, int((o["start"] - pad) / ENV_HOP)):int((o["emitEnd"] + pad) / ENV_HOP)] = False
    runs, i, n = [], 0, len(speech)
    bridge = int(0.25 / ENV_HOP)
    while i < n:
        if not speech[i]:
            i += 1
            continue
        j = i
        while j < n and (speech[j] or (j + bridge < n and speech[j:j + bridge].any())):
            j += 1
        # Speech that continues an aligned word without a pause is that word's
        # elongated tail, not unexplained recitation: start at a fresh onset.
        k = i
        while k < j and k > 0 and voiced[k - 1]:
            k += 1
        if (j - k) * ENV_HOP >= min_len:
            runs.append((k * ENV_HOP, j * ENV_HOP))
        i = j
    return runs


def search(lp: np.ndarray, frame: float, env, greedy: list, params: dict | None = None) -> dict | None:
    regions = find_regions(greedy)
    if not regions:
        return None
    cl = class_logprobs(lp)
    scored = []
    for region in regions:
        lat = Lattice(region)
        if params:
            lat.params = {**getattr(lat, "params", {}), **params}
        states, total = viterbi(cl, lat)
        scored.append((total, region, lat, states))
    scored.sort(key=lambda x: -x[0])
    total, region, lat, states = scored[0]
    occs = occurrences(states, lat, cl, frame)
    return {"total": total, "region": region, "occs": occs,
            "alternatives": [{"region": [r[0], r[-1]], "score": round(s, 2)} for s, r, *_ in scored[1:]]}


def repeats_in(words: list[dict]) -> list[dict]:
    """Each backward jump in the word timeline, with the two spoken copies of the
    repeated words: (key, word) ranges and their times."""
    order = {k: i for i, k in enumerate(assets()[3])}
    words = [w for w in words if not is_formula(w["key"])]
    pos = [(order[w["key"]], w["word"]) for w in words]
    found = []
    for i in range(1, len(words)):
        if pos[i] > pos[i - 1]:
            continue
        j = i
        while j + 1 < len(words) and pos[j + 1] > pos[j] and pos[j + 1] <= pos[i - 1]:
            j += 1
        second = words[i:j + 1]
        wanted = {(w["key"], w["word"]) for w in second}
        first = [w for w in words[:i] if (w["key"], w["word"]) in wanted][-len(second):]
        if first:
            found.append({"words": [f"{w['key']}#{w['word']}" for w in second],
                          "copy1": [first[0]["start"], first[-1]["end"]], "copy2": [second[0]["start"], second[-1]["end"]]})
    return found


def repeat_similarity(audio: np.ndarray, rep: dict) -> dict:
    """Recognizer-independent evidence for a repeat: the two copies' MFCC DTW cost
    relative to same-length segments elsewhere in the clip. A genuine repeat by
    the same voice is far closer than any other stretch of the recitation."""
    import librosa

    def feats(s, e):
        x = audio[int(s * 16000):int(e * 16000)]
        m = librosa.feature.mfcc(y=x, sr=16000, n_mfcc=20, hop_length=160)[1:]
        m = (m - m.mean(1, keepdims=True)) / (m.std(1, keepdims=True) + 1e-6)
        return np.vstack([m, np.full((1, m.shape[1]), 0.1)])  # no all-zero frames (cosine undefined)

    def cost(a, b):
        d, wp = librosa.sequence.dtw(X=a, Y=b, metric="cosine")
        return float(d[-1, -1] / len(wp))

    (a0, a1), (b0, b1) = rep["copy1"], rep["copy2"]
    length = a1 - a0
    if length < 0.4 or b1 - b0 < 0.4:
        return {"pair": None, "controlMin": None, "ratio": None, "reason": "copies_too_short"}
    x = feats(a0, a1)
    pair = cost(x, feats(b0, b1))
    total = len(audio) / 16000
    controls = [cost(x, feats(s, s + length)) for s in np.arange(0.5, total - length - 0.5, max(1.0, length / 2))
                if s + length <= a0 - 0.2 or s >= a1 + 0.2 if (s + length <= b0 - 0.2 or s >= b1 + 0.2)]
    if len(controls) < 3:
        return {"pair": round(pair, 3), "controlMin": None, "ratio": None, "reason": "too_few_controls"}
    low = float(np.min(controls))
    return {"pair": round(pair, 3), "controlMin": round(low, 3), "ratio": round(pair / low, 3)}


def align_logprobs(lp: np.ndarray, frame: float, env: np.ndarray | None = None, audio_loader=None,
                   extra_runs: list[tuple[float, float]] = (), local_view: str | None = None,
                   params: dict | None = None) -> dict:
    """`extra_runs` (seconds) are re-decoded on their own like unexplained speech,
    with `local_view` (default: the stock model); the engine passes spans the
    phonetic cross-check heard but the first decode did not explain."""
    greedy = greedy_words(lp)
    found = search(lp, frame, env, greedy, params)
    if not found:
        return {"status": "no_passage", "words": [], "greedy": " ".join(w[0] for w in greedy)}
    recovered = []
    runs = [(s0, s1, None) for s0, s1 in (unexplained_speech(found["occs"], env) if audio_loader else [])]
    runs += [(s0, s1, local_view) for s0, s1 in extra_runs]
    if runs:
        # Full-context attention can suppress the first copy of a repeated
        # passage: decode each unexplained speech run on its own and search again.
        audio = audio_loader()
        lp = lp.copy()
        for s0, s1, view in runs:
            a, b = max(0.0, s0 - 0.5), min(len(audio) / 16000, s1 + 0.5)
            piece = audio[int(a * 16000):int(b * 16000)]
            local = posteriors_view(piece, view) if view else posteriors(piece)
            f0, f1 = int(round(s0 / frame)), min(lp.shape[0], int(round(s1 / frame)))
            k0 = int(round((s0 - a) / frame))
            m = min(f1 - f0, local.shape[0] - k0)
            lp[f0:f0 + m] = local[k0:k0 + m]
            recovered.append([round(s0, 2), round(s1, 2)])
        greedy = greedy_words(lp)
        found = search(lp, frame, env, greedy, params) or found
    occs = found["occs"]
    refine_onsets(occs, env)
    words = to_corpus_words(occs)
    return {"status": "aligned", "region": found["region"], "score": round(found["total"], 2),
            "alternatives": found["alternatives"], "recoveredRuns": recovered,
            "greedy": " ".join(w[0] for w in greedy), "words": words}


def align(path: Path) -> dict:
    started = time.time()
    audio = decode(path)
    lp = posteriors_view(audio)
    frame = len(audio) / 16000 / lp.shape[0]
    result = align_logprobs(lp, frame, envelope(audio), lambda: audio)
    result.update(frameSeconds=round(frame, 5), seconds=round(time.time() - started, 2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    text = json.dumps(align(args.input), ensure_ascii=False, indent=1)
    if args.json:
        args.json.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
