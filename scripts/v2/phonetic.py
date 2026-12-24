#!/usr/bin/env python3
"""Phonetic cross-check of a v2 alignment with an independent acoustic model.

The aligner's acoustic model (Tilawa FastConformer, full-context attention) can
hear a repeated phrase only once and stretch the words of one copy over both.
Muaalem (obadx/muaalem-model-v3_2, MIT; a Wav2Vec2-BERT phoneme CTC trained on
Quran recitation, pinned in models/muaalem-v3_2) is a different architecture
and training set and emits both copies. This module decodes its phonemes and
compares their consonant skeleton with the skeleton of the words the job
claims, in time order (repeats included):

  heard-not-claimed  a run of >= MIN_RUN skeleton letters the reciter said that
                     no claimed word explains (typically a missed repeat)
  claimed-not-heard  a run of >= MIN_RUN letters the job shows that was not said

Either one holds the job (fail closed). Runs touching the clip's first or last
EDGE seconds are ignored: clips cut mid-word there by design.

Calibration (11 December 2026, 132 benchmark clips, reviewed26 + seed1 + words11 +
words12): MIN_RUN 6 flagged 3 of 13 wrong clips and 0 of 119 correct ones;
5 -> 1 correct held, 4 -> 5, 3 -> 18. A single wrong word is below this
resolution; this check targets missing or invented phrases.

Provider: CUDA by default (QP_PHONETIC_DEVICE=cpu to choose CPU); never a
silent fallback.
"""
from __future__ import annotations

import json
import os
import re
import sys
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models/muaalem-v3_2"
MIN_RUN = 6
EDGE = 1.5
LOCAL_PAD = 0.1     # a heard letter this close to a shown word may belong to it
OWN_SHARE = 0.5     # share of a word's own letters heard over its own time
WINDOW = 30.0          # seconds per decode window (1 s of context each side)
_VOWELS = set("َُِّْۡٓ")
_LONG = {"ۥ": "و", "ۦ": "ي", "ة": "ه", "ى": "ي"}


def device() -> str:
    return os.environ.get("QP_PHONETIC_DEVICE", "cuda")


# QP_PHONE_MODEL picks the phoneme model: "muaalem" (default) or "qpw2v"
# (uabbas79/quran-phoneme-w2v-bert v4.2.2, MIT, pinned in models/qpw2vbert-v4.2.2;
# a Wav2Vec2BertForCTC on the same 43 phoneme symbols, trained on more reciters
# and band-limited audio, with its own log-mel normalisation).
QPW2V = ROOT / "models/qpw2vbert-v4.2.2"


TAIL_FRAMES = 2   # the last frames of a clip may fall past the model's final output frame

# QP_MUAALEM_WEIGHTS names a fine-tuned muaalem checkpoint (a save_pretrained folder
# under models/muaalem-ft) to evaluate instead of the released weights. Vocabulary
# and feature extractor stay the released ones; model_id() records the checkpoint.
FINETUNED = ROOT / "models/muaalem-ft"


def _weights() -> Path:
    name = os.environ.get("QP_MUAALEM_WEIGHTS")
    if not name:
        return MODEL
    path = (FINETUNED / name).resolve()
    if path.parent != FINETUNED.resolve() or not (path / "model.safetensors").is_file():
        raise RuntimeError(f"QP_MUAALEM_WEIGHTS={name!r}: no models/muaalem-ft/{name}/model.safetensors")
    return path


def model_name() -> str:
    name = os.environ.get("QP_PHONE_MODEL", "muaalem")
    if name not in ("muaalem", "qpw2v"):
        raise RuntimeError(f"QP_PHONE_MODEL={name!r}: expected muaalem or qpw2v")
    return name


def _qpw2v_features(audio: np.ndarray) -> dict:
    """The log-mel features qpw2v was trained on: per-bin variance floored at the median bin."""
    import torch
    import torchaudio
    f = torchaudio.compliance.kaldi.fbank(torch.as_tensor(audio, dtype=torch.float32)[None] * 32768.0,
                                          num_mel_bins=80, frame_length=25.0, frame_shift=10.0, dither=0.0,
                                          preemphasis_coefficient=0.97, remove_dc_offset=True, window_type="povey",
                                          round_to_power_of_two=True, low_freq=20.0, high_freq=0.0, use_energy=False,
                                          snip_edges=True, sample_frequency=16000)
    var = f.var(0, keepdim=True, unbiased=True)
    f = (f - f.mean(0, keepdim=True)) / torch.sqrt(var.clamp(min=float(var.median())) + 1e-7)
    if len(f) % 2:
        f = torch.cat([f, torch.ones(1, 80)])
    return {"input_features": f.reshape(1, len(f) // 2, 160)}


def _model(name: str | None = None):
    return _load(name or model_name())


@lru_cache(None)
def _load(name: str):
    import torch
    if name == "qpw2v":
        from transformers import Wav2Vec2BertForCTC
        dev = device()
        if dev == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("QP_PHONETIC_DEVICE=cuda but CUDA is unavailable (no automatic CPU fallback)")
        dtype = torch.float16 if dev == "cuda" else torch.float32
        model = Wav2Vec2BertForCTC.from_pretrained(str(QPW2V), local_files_only=True, use_safetensors=True,
                                                   dtype=dtype).eval().to(dev)
        vocab = json.loads((QPW2V / "vocab.json").read_text(encoding="utf-8"))["phonemes"]
        if vocab != json.loads((MODEL / "vocab.json").read_text(encoding="utf-8"))["phonemes"] or model.config.vocab_size != len(vocab):
            raise RuntimeError("qpw2v phoneme vocabulary differs from muaalem's: its columns cannot be compared")
        inverse = {i: p for p, i in vocab.items()}
        return model, _qpw2v_features, inverse, 0.04, dtype
    from transformers import SeamlessM4TFeatureExtractor
    sys.path.insert(0, str(ROOT / "scripts"))
    from lib.muaalem.configuration_multi_level_ctc import Wav2Vec2BertForMultilevelCTCConfig
    from lib.muaalem.modeling_multi_level_ctc import Wav2Vec2BertForMultilevelCTC
    dev = device()
    if dev == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("QP_PHONETIC_DEVICE=cuda but CUDA is unavailable (no automatic CPU fallback)")
    config = Wav2Vec2BertForMultilevelCTCConfig(**json.loads((MODEL / "config.json").read_text(encoding="utf-8")))
    config._attn_implementation = "eager"
    dtype = torch.float16 if dev == "cuda" else torch.float32
    model = Wav2Vec2BertForMultilevelCTC.from_pretrained(str(_weights()), config=config, local_files_only=True,
                                                         use_safetensors=True, dtype=dtype).eval().to(dev)
    processor = SeamlessM4TFeatureExtractor(**json.loads((MODEL / "preprocessor_config.json").read_text(encoding="utf-8")))
    inverse = {i: p for p, i in json.loads((MODEL / "vocab.json").read_text(encoding="utf-8"))["phonemes"].items()}
    step = .01 * processor.stride * (config.adapter_stride ** config.num_adapter_layers if config.add_adapter else 1)
    return model, processor, inverse, step, dtype


def _logits(audio: np.ndarray, name: str | None = None) -> np.ndarray:
    """Phoneme log-probabilities (frames x vocab) of one piece of audio."""
    import torch
    name = name or model_name()
    model, processor, inverse, step, dtype = _model(name)
    if name == "qpw2v":
        feats = {k: v.to(device()) for k, v in processor(audio).items()}
    else:
        feats = processor(audio, sampling_rate=16000, return_tensors="pt")
        feats = {k: v.to(device()) for k, v in feats.items()}
    feats["input_features"] = feats["input_features"].to(dtype)
    with torch.inference_mode():
        logits = model(**feats).logits
        logits = logits[0] if name == "qpw2v" else logits["phonemes"][0]
        return torch.log_softmax(logits.float(), -1).cpu().numpy()


def logprobs(audio: np.ndarray, name: str | None = None) -> tuple[np.ndarray, float]:
    """Log-probabilities for the whole clip on one frame grid, decoded in
    WINDOW-second pieces with 1 s of context each side; and the frame step (s)."""
    step = _model(name)[3]
    sr, total = 16000, len(audio) / 16000
    n = max(1, int(np.ceil(total / step)))
    out = None
    s = 0.0
    while s < total:
        e = min(total, s + WINDOW)
        a, b = max(0.0, s - 1.0), min(total, e + 1.0)
        piece = _logits(audio[int(a * sr):int(b * sr)], name)
        if not np.isfinite(piece).all():     # context frames included: a NaN anywhere taints the window
            raise RuntimeError(f"{name or model_name()}: non-finite log-probabilities (numeric overflow or bad audio)")
        if out is None:
            out = np.zeros((n, piece.shape[1]))
            out[:, 0] = 0.0
            out[:, 1:] = -30.0
            filled = np.zeros(n, bool)
        for i in range(piece.shape[0]):
            t = a + i * step
            k = int(round(t / step))
            if s <= t < e and k < n:
                out[k] = piece[i]
                filled[k] = True
        s = e
    # every frame must come from the model (a short window output would leave padding)
    if out is None or not filled[:max(1, n - TAIL_FRAMES)].all():
        raise RuntimeError(f"{name or model_name()}: the model returned too few frames for the audio")
    return out, step


def phones(audio: np.ndarray) -> list[tuple[float, str]]:
    """Greedy phonemes with times (s)."""
    lp, step = logprobs(audio)
    inverse = _model()[2]
    ids = lp.argmax(1)
    out, prev = [], 0
    for i, t in enumerate(ids):
        if t != prev and t != 0:
            out.append((i * step, inverse[int(t)]))
        prev = t
    return out


def _skeleton_phones(ph):
    out = []
    for t, x in ph:
        x = _LONG.get(x, x)
        if x in _VOWELS or x == "ا" or not re.fullmatch(r"[ء-ي]", x):
            continue
        if out and out[-1][1] == x:
            continue
        out.append((t, x))
    return out


SUN = "تثدذرزسشصضطظلن"


def skeleton(text: str) -> str:
    import align as A
    # The article's lam is silent before a sun letter: written with no vowel or
    # sukun of its own, followed by the doubled letter (ٱلشَّمْسِ, لِلظَّـٰلِمِينَ).
    # ٱلَّذِينَ keeps its lam: the shadda is on the lam itself.
    s = A.norm(re.sub(r"ل(?=[%s][\u064b-\u0650\u0652]*\u0651)" % SUN.replace("ل", ""), "", text))
    s = re.sub(r"[^ء-ي]", "", s.replace("ا", ""))
    return re.sub(r"(.)\1+", r"\1", s)


PAUSE = 0.3   # a gap this long ends the word before it in its stop form and starts the next in its start form


def _phone_skeleton(p: str) -> str:
    return "".join(x for _, x in _skeleton_phones([(0.0, c) for c in p]))


def spoken_skeletons(ordered: list[dict], word_text) -> list[str]:
    """Consonant skeleton of each claimed word as it is pronounced, from the
    engine's phoneme table: its connected form, its stop form before a pause and
    its start form after one (ذَرَّةٍ is said ذَرَّتِن in connected speech; فَمَن
    before يَعْمَلْ is فَمَي). The written skeleton (ذره، فمن) differs from what any
    model hears, so a well-heard repeat of such words looked unheard. A word the
    phonetizer joins with a neighbour keeps its written skeleton."""
    import phones as PN
    tab, out = PN.table(), []
    for i, w in enumerate(ordered):
        formula = w["key"].startswith("formula:")
        rows = (tab["formulas"] if formula else tab["ayahs"]).get(w["key"])
        mw = w.get("modelWord", w["word"] if formula else None)
        # one model word for exactly this one display word (37:130 «إِلْ يَاسِينَ» is two model words)
        one_to_one = formula or rows is not None and mw is not None and 0 <= mw < len(rows) and \
            PN.corpus_map(w["key"])[mw] == (w["word"],) and \
            sum(w["word"] in c for c in PN.corpus_map(w["key"])) == 1
        if rows is None or mw is None or not 0 <= mw < len(rows) or not one_to_one:
            out.append(skeleton(word_text(w)))
            continue
        r = rows[mw]
        start = i == 0 or w["start"] - ordered[i - 1]["end"] >= PAUSE
        stop = i == len(ordered) - 1 or ordered[i + 1]["start"] - w["end"] >= PAUSE
        sk = _phone_skeleton(r["stop"] if stop else r["wasl"])
        if start:   # the start form differs at its opening only (hamzat al-wasl)
            s0, sw = _phone_skeleton(r["start"]), _phone_skeleton(r["wasl"])
            if sw and s0 != sw and s0.endswith(sw):
                sk = s0[:len(s0) - len(sw)] + sk
        out.append(sk)
    return out


def compare(ph: list[tuple[float, str]], total: float, words: list[dict], word_text, spoken: bool = False) -> dict:
    """Pure comparison of heard phonemes `ph` with the claimed words, by their
    written skeletons or (`spoken`) their pronounced ones."""
    ph = _skeleton_phones(ph)
    ordered = sorted(words, key=lambda w: w["start"])
    skel = spoken_skeletons(ordered, word_text) if spoken else [skeleton(word_text(w)) for w in ordered]
    # Each letter's weight is how many skeleton letters it stands for: 1, plus the
    # glottal stops removed just before it (spoken mode). Run lengths are summed weights,
    # so removing «ء» from matching does not shorten what counts as a run (113:1 «قُلْ
    # أَعُوذُ» said twice is six letters, as before, not the five left without «ء»).
    wskel = [[1] * len(k) for k in skel]
    wheard = [1] * len(ph)
    if spoken:
        # The glottal stop is the least reliable letter either way (hamzat al-wasl comes
        # and goes with pauses; models drop or add it): a stray one let the diff pair a
        # cut word's neighbours and hide its whole run (9:112 «ٱلْحَـٰمِدُونَ»).
        def strip(letters):
            kept, weight, pend = [], [], 0
            for x in letters:
                if (x[1] if isinstance(x, tuple) else x) == "ء":
                    pend += 1
                    continue
                kept.append(x)
                weight.append(1 + pend)
                pend = 0
            if pend and weight:
                weight[-1] += pend
            return kept, weight
        ph, wheard = strip(ph)
        stripped = [strip(k) for k in skel]
        skel = ["".join(k) for k, _ in stripped]
        wskel = [w for _, w in stripped]
    heard, times = "".join(x for _, x in ph), [t for t, _ in ph]
    wexp: list[int] = []

    def claimed(ws: list[dict]) -> tuple[str, list[int]]:
        text, owner = "", []
        for i, w in enumerate(ws):
            s, ws_ = skel[i], wskel[i]
            if text and s and text[-1] == s[0]:
                s, ws_ = s[1:], ws_[1:]
            text += s
            owner += [i] * len(s)
            wexp.extend(ws_)
        return text, owner

    def missing_run(a0, a1, b0, b1) -> bool:
        n_extra, n_missing = sum(wheard[a0:a1]), sum(wexp[b0:b1])
        return n_missing >= MIN_RUN and n_missing - n_extra >= MIN_RUN - 2

    expected, owner = claimed(ordered)
    matcher = SequenceMatcher(None, heard, expected, autojunk=False)
    extra, missing = [], []
    for op, a0, a1, b0, b1 in matcher.get_opcodes():
        if op == "equal":
            continue
        n_extra, n_missing = sum(wheard[a0:a1]), sum(wexp[b0:b1])
        t0 = times[a0] if a0 < len(times) else total
        t1 = times[a1 - 1] if a1 > a0 else t0
        if n_extra >= MIN_RUN and n_extra - n_missing >= MIN_RUN - 2:
            extra.append({"kind": "heard-not-claimed", "start": round(t0, 2), "end": round(t1, 2),
                          "heard": heard[a0:a1], "claimed": expected[b0:b1]})
        if missing_run(a0, a1, b0, b1):
            missing.append({"kind": "claimed-not-heard", "at": round(t0, 2),
                            "heard": heard[a0:a1], "claimed": expected[b0:b1],
                            "owners": sorted(set(owner[b0:b1]))})
    # A heard run and a claimed run with the same letters are one passage the
    # global diff matched to the other copy of a repeat: not a discrepancy.
    def same(x, y):
        return SequenceMatcher(None, x["heard"], y["claimed"], autojunk=False).ratio() >= .7
    paired = [(x, y) for x in extra for y in missing if same(x, y)]
    drop = {id(v) for pair in paired for v in pair}
    # The global diff is greedy and can pair the two copies of a repeat wrongly.
    # A heard run is explained when the words the subtitles place over that same
    # time (real overlap, covering at least half the run) read the same; each
    # shown word explains at most one run, so a second, real occurrence is kept.
    used: set[int] = set()
    bare = lambda q: q.replace("ء", "")    # the written skeleton drops a seated hamza
    heard_of = {}                          # expected letter -> the heard letter the diff matched to it
    for a, b, size in matcher.get_matching_blocks():
        for k in range(size):
            heard_of[b + k] = a + k

    def under(x0, x1, letters, skip):
        """Unused shown words over [x0, x1] (covering half of it) that read `letters`."""
        span = max(x1 - x0, 1e-6)
        over = [i for i, w in enumerate(ordered)
                if i not in used and i not in skip and min(w["end"], x1) - max(w["start"], x0) > 0]
        covered = sum(min(ordered[i]["end"], x1) - max(ordered[i]["start"], x0) for i in over)
        shown = "".join(skel[i] for i in over)
        ok = over and covered >= 0.5 * span and \
            SequenceMatcher(None, bare(letters), bare(shown), autojunk=False).ratio() >= .7
        return over if ok else None
    for x in sorted(extra, key=lambda f: f["start"]):
        over = under(x["start"], x["end"], x["heard"], set())
        if not over:
            continue
        # The diff matched these words' letters to some heard copy. If that copy lies
        # elsewhere, explaining x by time swaps the two copies: the other copy is then
        # what needs shown words over it (98:1 «ٱلَّذِينَ كَفَرُوا» said twice, shown once).
        lo = min(ordered[i]["start"] for i in over) - LOCAL_PAD
        hi = max(ordered[i]["end"] for i in over) + LOCAL_PAD
        away = sorted(a for b, a in heard_of.items() if owner[b] in over and not lo <= times[a] <= hi)
        # Letters away before the words and letters away after them are separate copies:
        # one span across both would cover x itself and could never read like one copy.
        sides = [[a for a in away if times[a] < lo], [a for a in away if times[a] > hi]]
        unexplained = None
        for side in sides:
            if sum(wheard[a] for a in side) < MIN_RUN:
                continue
            z0, z1 = side[0], side[-1] + 1
            other = under(times[z0], times[z1 - 1], heard[z0:z1], set(over))
            if not other:
                unexplained = (z0, z1)
                break
            used.update(other)
        if unexplained:
            z0, z1 = unexplained
            x.update(start=round(times[z0], 2), end=round(times[z1 - 1], 2), heard=heard[z0:z1])
            continue
        drop.add(id(x))
        used.update(over)
    # Likewise a claimed run: the global diff is greedy, so one poorly heard copy of
    # a repeat can make it pair the other copy's sounds with it and report a phantom
    # run (3:42 وطهرك twice). Give each heard letter to the one shown word whose time
    # holds it (or the nearest within LOCAL_PAD); the run is explained only when
    # every word it belongs to, and every identical copy near it, has at least half
    # its own letters heard that way.
    # A copy nobody said, or a word squeezed between its neighbours, gets nothing.
    own: dict[int, str] = {}
    for t, x in ph:
        best, gap = None, LOCAL_PAD
        for i, w in enumerate(ordered):
            d = 0.0 if w["start"] <= t <= w["end"] else min(abs(t - w["start"]), abs(t - w["end"]))
            if d <= gap and (best is None or d < gap):
                best, gap = i, d
        if best is not None:
            own[best] = own.get(best, "") + x
    for y in missing:
        if id(y) in drop:
            continue
        def heard_share(i):
            sk = skel[i]
            got = sum(m.size for m in SequenceMatcher(None, sk, own.get(i, ""), autojunk=False).get_matching_blocks())
            return got / max(1, len(sk))
        # the diff may have blamed the wrong copy of a repeat: identical copies near
        # the run must be heard too
        texts = {skel[i] for i in y["owners"]}
        near = range(max(0, min(y["owners"]) - 2), min(len(ordered), max(y["owners"]) + 3))
        judged = set(y["owners"]) | {i for i in near if skel[i] in texts}
        if all(heard_share(i) >= OWN_SHARE for i in judged):
            drop.add(id(y))
    findings = [f for f in extra if id(f) not in drop and f["start"] > EDGE and f["end"] < total - EDGE]
    findings += [{**{k: v for k, v in f.items() if k != "owners"},
                  "words": [[ordered[i]["key"], ordered[i]["word"], ordered[i]["start"], ordered[i]["end"]]
                            for i in f["owners"]]} for f in missing if id(f) not in drop]
    return {"similarity": round(matcher.ratio(), 3), "findings": findings,
            "mirroredPairs": len(paired)}


def check(audio: np.ndarray, words: list[dict], word_text) -> dict:
    """Compare heard phonemes with the claimed words. `word_text(w)` gives a
    claimed word's display Arabic."""
    result = compare(phones(audio), len(audio) / 16000, words, word_text)
    return {"model": model_id(), "device": device(), **result}


def model_id() -> str:
    if model_name() == "qpw2v":
        return "uabbas79/quran-phoneme-w2v-bert@v4.2.2"
    base = "obadx/muaalem-model-v3_2@" + json.loads((MODEL / "provenance.json").read_text(encoding="utf-8"))["revision"][:12]
    w = _weights()
    return base if w == MODEL else f"{base}+ft:{w.name}@{_file_sha(w / 'model.safetensors')[:12]}"


@lru_cache(None)
def _file_sha(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()
