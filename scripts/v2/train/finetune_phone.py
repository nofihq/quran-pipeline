#!/usr/bin/env python3
"""Fine-tune the muaalem phoneme model (the engine's recognizer) for creator audio.

Training clips are the same Quran.com recitations as the letter model's
(scripts/v2/train/data.py), with exact canonical phoneme labels from the
engine's own phoneme table: each word's connected form, its start form after a
break and its stop form before one. What is added:
  * creator effects (long dark reverb, drones and pads, muffling, compression,
    echo) on a share of clips, the words unchanged;
  * one interior word cut out of a share of clips, and out of the label, so the
    model learns to emit nothing for a word that is not there;
  * a presence guard: on clips whose words are all said once, the released
    model, listening to the clean copy, says when speech is emitted.
Only the upper encoder layers, the adapter and the phoneme head train.

  .venv/bin/python scripts/v2/train/finetune_phone.py --name phone-v1 --steps 3000
"""
from __future__ import annotations

import argparse
import difflib
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts/v2"))
sys.path.insert(0, str(ROOT / "scripts/v2/train"))
import data as D  # noqa: E402
import phones as PN  # noqa: E402
from finetune import VALID  # noqa: E402

MODEL = ROOT / "models/muaalem-v3_2"
OUT = ROOT / "models/muaalem-ft"


def word_phones(surah: int, ayah: int, word: int, start: bool, stop: bool) -> str:
    w = PN.table()["ayahs"][f"{surah}:{ayah}"][word]
    if start and stop:  # a word said alone: the start form's opening, the stop form's ending
        k = next((i for i, (a, b) in enumerate(zip(w["wasl"], w["stop"])) if a != b), min(len(w["wasl"]), len(w["stop"])))
        tail = w["wasl"][k:]
        return w["start"][:len(w["start"]) - len(tail)] + w["stop"][k:] if w["start"].endswith(tail) else w["stop"]
    if stop:
        return w["stop"]
    return w["start"] if start else w["wasl"]


def phone_labels(info: dict) -> list[int]:
    vocab = PN.vocab()
    spoken, breaks = info["spoken"], set(info["breaks"])
    text = "".join(word_phones(s, a, w, i == 0 or i - 1 in breaks, i == len(spoken) - 1 or i in breaks)
                   for i, (s, a, w) in enumerate(spoken))
    return [vocab[c] for c in text if c in vocab and vocab[c] != 0]


def features():
    from transformers import SeamlessM4TFeatureExtractor
    return SeamlessM4TFeatureExtractor(**json.loads((MODEL / "preprocessor_config.json").read_text()))


class Clips(torch.utils.data.IterableDataset):
    def __init__(self, seed, fx, delete_p, creator=0.0, exclude=frozenset(VALID)):
        self.seed, self.fx, self.delete_p, self.exclude, self.creator = seed, fx, delete_p, exclude, creator

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = random.Random(self.seed * 1000 + (info.id if info else 0))
        recs = D.load_all(self.exclude)
        weights = [len(r.audio) ** 0.5 for r in recs]
        creators = D.load_creators() if self.creator else []
        fe = features()
        while True:
            if creators and rng.random() < self.creator:
                audio, _, info = rng.choice(creators).sample(rng)
                info["repeat"] = "creator"   # no presence guard: the released model is what misses these words
            else:
                rec = rng.choices(recs, weights)[0]
                audio, _, info = D.sample_clip(rec, rng, delete_p=self.delete_p)
            if len(audio) > 22 * 16000:
                continue
            labels = phone_labels(info)
            if info.get("creator"):
                clean, audio = D.augment_pair(audio, rng, 0.0) if rng.random() < 0.3 else (audio, audio)
            else:
                clean, audio = D.augment_pair(audio, rng, self.fx)
            x = fe(audio, sampling_rate=16000, return_tensors="np")["input_features"][0]
            c = fe(clean, sampling_rate=16000, return_tensors="np")["input_features"][0]
            if len(labels) >= 3 and len(labels) * 1.1 + 2 < len(x) // 2:
                plain = info["repeat"] is None and info["deleted"] is None
                yield torch.from_numpy(x), torch.from_numpy(c), torch.tensor(labels), plain


def collate(batch):
    n = max(len(b[0]) for b in batch)
    x = torch.ones(len(batch), n, batch[0][0].shape[1])   # the extractor pads with 1
    c = torch.ones_like(x)
    mask = torch.zeros(len(batch), n, dtype=torch.long)
    for i, b in enumerate(batch):
        x[i, :len(b[0])], c[i, :len(b[1])], mask[i, :len(b[0])] = b[0], b[1], 1
    targets = torch.cat([b[2] for b in batch])
    return x, c, mask, targets, torch.tensor([len(b[2]) for b in batch]), torch.tensor([b[3] for b in batch])


def load(device="cuda"):
    from lib.muaalem.configuration_multi_level_ctc import Wav2Vec2BertForMultilevelCTCConfig
    from lib.muaalem.modeling_multi_level_ctc import Wav2Vec2BertForMultilevelCTC
    config = Wav2Vec2BertForMultilevelCTCConfig(**json.loads((MODEL / "config.json").read_text()))
    config._attn_implementation = "eager"
    return Wav2Vec2BertForMultilevelCTC.from_pretrained(str(MODEL), config=config, local_files_only=True,
                                                         use_safetensors=True).to(device)


def validation_set(n=90):
    recs = [r for r in D.load_all() if (r.rid, r.surah) in VALID]
    rng = random.Random(7)
    out = []
    for i in range(n):
        audio, _, info = D.sample_clip(rng.choice(recs), rng, repeat_p=0.3)
        labels = phone_labels(info)
        kind = "fx" if i % 3 == 2 else ("repeat" if info["repeat"] else "plain")
        out.append((D.creator_fx(audio, rng) if kind == "fx" else audio, labels, kind))
    return out


def cer(ref, hyp):
    sm = difflib.SequenceMatcher(None, ref, hyp, autojunk=False)
    return 1 - 2 * sum(m.size for m in sm.get_matching_blocks()) / max(1, len(ref) + len(hyp))


@torch.no_grad()
def evaluate(model, clips, fe):
    model.eval()
    scores = {"plain": [], "repeat": [], "fx": []}
    for audio, labels, kind in clips:
        x = torch.from_numpy(fe(audio, sampling_rate=16000, return_tensors="np")["input_features"]).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lp = model(x).logits["phonemes"][0].float()
        ids = lp.argmax(-1).tolist()
        hyp = [i for j, i in enumerate(ids) if i != 0 and (j == 0 or ids[j - 1] != i)]
        scores[kind].append(cer(labels, hyp))
    model.train()
    return {k: round(float(np.mean(v)), 4) for k, v in scores.items() if v}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--train-from", type=int, default=12, help="first encoder layer that trains")
    ap.add_argument("--fx", type=float, default=0.5)
    ap.add_argument("--delete-p", type=float, default=0.25)
    ap.add_argument("--creator", type=float, default=0.0, help="share of clips from cached creator posts")
    ap.add_argument("--distill", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    model = load()
    teacher = load().half().eval()
    for p in teacher.parameters():
        p.requires_grad = False
    for name, p in model.named_parameters():
        layer = name.split(".layers.")[1].split(".")[0] if ".encoder.layers." in name else None
        p.requires_grad = (layer is not None and int(layer) >= args.train_from) or ".adapter" in name \
            or "level_to_lm_head.phonemes" in name
    model.gradient_checkpointing_enable()
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    print("trainable parameters", sum(p.numel() for p in params), flush=True)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / args.warmup) * (
        0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps)))))
    loader = torch.utils.data.DataLoader(Clips(args.seed, args.fx, args.delete_p, args.creator), batch_size=args.batch,
                                         collate_fn=collate, num_workers=8, prefetch_factor=4, persistent_workers=True)
    fe = features()
    valid = validation_set()
    OUT.mkdir(parents=True, exist_ok=True)
    log = OUT / f"{args.name}.log.jsonl"
    log.write_text("")

    def record(entry):
        print(json.dumps(entry), flush=True)
        with log.open("a") as fh:
            fh.write(json.dumps(entry) + "\n")

    record({"step": 0, "args": vars(args), "cer": evaluate(model, valid, fe)})
    started, losses = time.time(), []
    for step, (x, c, mask, targets, tlens, plain) in enumerate(loader, 1):
        x, mask = x.cuda(non_blocking=True), mask.cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x, attention_mask=mask).logits["phonemes"]
        lp = F.log_softmax(logits.float(), -1)
        flen = model._get_feat_extract_output_lengths(mask.sum(-1)).long().clamp(max=lp.shape[1])
        loss = F.ctc_loss(lp.transpose(0, 1), targets.cuda(), flen, tlens.cuda(), blank=0,
                          reduction="mean", zero_infinity=True)
        if args.distill and plain.any():
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                tl = teacher(c.cuda()[plain].half(), attention_mask=mask[plain]).logits["phonemes"]
            p_t = 1 - F.softmax(tl.float(), -1)[..., 0]
            p_s = 1 - lp[plain][..., 0].exp()
            n = min(p_t.shape[1], p_s.shape[1])
            frames = (torch.arange(n, device=p_s.device)[None] < flen[plain][:, None]).float()
            bce = F.binary_cross_entropy(p_s[:, :n].clamp(1e-5, 1 - 1e-5), p_t[:, :n].clamp(0, 1), reduction="none")
            loss = loss + args.distill * (bce * frames).sum() / frames.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        losses.append(float(loss))
        if step % 50 == 0:
            record({"step": step, "loss": round(float(np.mean(losses[-50:])), 4), "sec": round(time.time() - started)})
        if step % args.eval_every == 0 or step == args.steps:
            record({"step": step, "cer": evaluate(model, valid, fe)})
            model.save_pretrained(OUT / args.name, safe_serialization=True)
        if step >= args.steps:
            break


if __name__ == "__main__":
    main()
