#!/usr/bin/env python3
"""Fine-tune the Tilawa rebuild into the repeat-aware aligner model.

What changes against the released model:
  * labels contain every spoken copy of a repeated phrase, so the CTC head is
    trained to emit repeats instead of suppressing them;
  * self-attention is trained under random local windows (+-16/32/64 frames)
    as well as full context, so inference can bound how far a frame looks and
    long clips cannot collapse;
  * targets use plain-letter pieces only (the aligner reads letters).
The network shape is unchanged: one model, exportable to one ONNX file.

  .venv/bin/python scripts/v2/train/finetune.py --name aligner-v1 --steps 2500
"""
from __future__ import annotations

import argparse
import difflib
import json
import math
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/v2"))
sys.path.insert(0, str(ROOT / "scripts/v2/train"))
import data as D  # noqa: E402
import tilawa_torch as tt  # noqa: E402

OUT = ROOT / "models/quranpipeline-aligner"
BLANK = 1024
WINDOWS = [(16, 0.2), (32, 0.35), (64, 0.25), (None, 0.2)]
# Recitations kept out of training and used only for the loss/CER curve.
VALID = {(161, 18), (6, 20), (9, 37), (2, 28), (97, 26)}


class Clips(torch.utils.data.IterableDataset):
    def __init__(self, seed: int, exclude=frozenset(VALID), fx: float = 0.0, delete_p: float = 0.0,
                 creator: float = 0.0):
        self.seed, self.exclude, self.fx, self.delete_p, self.creator = seed, exclude, fx, delete_p, creator

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = random.Random(self.seed * 1000 + (info.id if info else 0))
        recs = D.load_all(self.exclude)
        weights = [len(r.audio) ** 0.5 for r in recs]  # flatten long surahs' share
        creators = D.load_creators() if self.creator else []
        while True:
            if creators and rng.random() < self.creator:
                # a creator's own audio; no presence guard (the released model is what misses these words)
                audio, labels, info = rng.choice(creators).sample(rng)
                clean, audio = D.augment_pair(audio, rng, 0.0) if rng.random() < 0.3 else (audio, audio)
                info["repeat"] = "creator"
            else:
                rec = rng.choices(recs, weights)[0]
                audio, labels, info = D.sample_clip(rec, rng, delete_p=self.delete_p)
                clean, audio = D.augment_pair(audio, rng, self.fx)
            frames = len(audio) // 1280
            if 3 <= len(labels) and len(labels) * 1.2 + 2 < frames and len(audio) < 30 * 16000:
                # the presence guard applies to clips whose words are all said once
                plain = info["repeat"] is None and info["deleted"] is None
                yield torch.from_numpy(audio), torch.tensor(labels, dtype=torch.long), plain, torch.from_numpy(clean)


def collate(batch):
    audio = [b[0] for b in batch]
    lengths = torch.tensor([len(a) for a in audio])
    padded = torch.zeros(len(audio), int(lengths.max()))
    for i, a in enumerate(audio):
        padded[i, :len(a)] = a
    clean = torch.zeros_like(padded)
    for i, b in enumerate(batch):
        clean[i, :len(b[3])] = b[3]
    targets = torch.cat([b[1] for b in batch])
    return (padded, lengths, targets, torch.tensor([len(b[1]) for b in batch]), torch.tensor([b[2] for b in batch]),
            clean)


def spec_augment(feats: torch.Tensor, flen: torch.Tensor) -> torch.Tensor:
    feats = feats.clone()
    b, f, t = feats.shape
    for i in range(b):
        for _ in range(2):
            w = random.randint(0, 12)
            f0 = random.randint(0, f - w)
            feats[i, f0:f0 + w] = 0
        n = int(flen[i])
        for _ in range(max(1, n // 400)):
            w = random.randint(0, min(25, max(1, n // 20)))
            t0 = random.randint(0, max(0, n - w))
            feats[i, :, t0:t0 + w] = 0
    return feats


def letters(ids, vocab) -> str:
    return re.sub(r"[^ء-ي]", "", D.norm("".join(vocab[int(i)] for i in ids)))


def greedy_ids(lp: torch.Tensor) -> list[int]:
    ids = lp.argmax(-1).tolist()
    out, prev = [], -1
    for i in ids:
        if i != prev and i != BLANK:
            out.append(i)
        prev = i
    return out


def cer(ref: str, hyp: str) -> float:
    sm = difflib.SequenceMatcher(None, ref, hyp, autojunk=False)
    match = sum(m.size for m in sm.get_matching_blocks())
    return 1 - (2 * match) / max(1, len(ref) + len(hyp))


def validation_set(n: int = 120):
    recs = [r for r in D.load_all() if (r.rid, r.surah) in VALID]
    rng = random.Random(7)
    clips = []
    for i in range(n):
        audio, labels, info = D.sample_clip(rng.choice(recs), rng, repeat_p=0.5)
        clips.append((D.augment(audio, rng) if i % 2 else audio, labels,
                      "repeat" if info["repeat"] is not None else "plain"))
    for i in range(n // 2):  # the same held-out recitations under creator effects
        audio, labels, info = D.sample_clip(rng.choice(recs), rng, repeat_p=0.0)
        clips.append((D.creator_fx(audio, rng), labels, "fx"))
    return clips


@torch.no_grad()
def evaluate(model, clips, vocab, window) -> dict:
    model.eval()
    scores = {"plain": [], "repeat": [], "fx": []}
    for audio, labels, kind in clips:
        x = torch.from_numpy(audio)[None].cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lp, _ = model(x, torch.tensor([len(audio)], device="cuda"), window)
        scores[kind].append(cer(letters(labels, vocab), letters(greedy_ids(lp[0].float()), vocab)))
    model.train()
    return {k: round(float(np.mean(v)), 4) for k, v in scores.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", help="start from models/quranpipeline-aligner/INIT.pt (also the presence teacher)")
    ap.add_argument("--fx", type=float, default=0.0, help="share of clips with creator effects")
    ap.add_argument("--delete-p", type=float, default=0.0, help="share of clips with one word cut out")
    ap.add_argument("--creator", type=float, default=0.0, help="share of clips from cached creator posts")
    ap.add_argument("--distill", type=float, default=1.0,
                    help="weight of the emission-presence guard against the released model on clips without repeats")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    vocab = {int(k): v for k, v in json.loads(D.VOCAB.read_text()).items()}
    model = tt.load("cuda")
    if args.init:
        model.load_state_dict(torch.load(OUT / f"{args.init}.pt", map_location="cuda", weights_only=False)["state_dict"])
    teacher = tt.Tilawa().cuda().eval()
    teacher.load_state_dict(model.state_dict())
    for p in teacher.parameters():
        p.requires_grad = False
    model.train()
    for p in model.pre_encode.parameters():
        p.requires_grad = False
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / args.warmup) * (
        0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps)))))
    loader = torch.utils.data.DataLoader(Clips(args.seed, fx=args.fx, delete_p=args.delete_p, creator=args.creator), batch_size=args.batch, collate_fn=collate,
                                         num_workers=8, prefetch_factor=4, persistent_workers=True)
    valid = validation_set()
    OUT.mkdir(parents=True, exist_ok=True)
    log = OUT / f"{args.name}.log.jsonl"
    log.write_text("")

    def record(entry):
        print(json.dumps(entry), flush=True)
        with log.open("a") as fh:
            fh.write(json.dumps(entry) + "\n")

    record({"step": 0, "args": vars(args), **{f"cer_w{w}": evaluate(model, valid, vocab, w) for w in (32, None)}})
    started, losses = time.time(), []
    for step, (audio, lengths, targets, tlens, plain, clean) in enumerate(loader, 1):
        window = random.choices([w for w, _ in WINDOWS], [p for _, p in WINDOWS])[0]
        audio, lengths, plain = audio.cuda(non_blocking=True), lengths.cuda(), plain.cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lp, flen = model(audio, lengths, window, feat_aug=spec_augment)
        loss = F.ctc_loss(lp.float().transpose(0, 1), targets.cuda(), flen, tlens.cuda(), blank=BLANK,
                          reduction="mean", zero_infinity=True)
        if args.distill and plain.any():
            # Emission-presence guard: on clips without a repeat the released model
            # is trusted about *when* speech is emitted (not which pieces), so the
            # fine-tune cannot learn to drop words it already heard.
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                tlp, _ = teacher(clean.cuda(non_blocking=True)[plain], lengths[plain])
            p_t = 1 - tlp.float()[..., BLANK].exp()
            p_s = 1 - lp.float()[plain][..., BLANK].exp()
            frames = (torch.arange(p_s.shape[1], device=p_s.device)[None] < flen[plain][:, None]).float()
            bce = F.binary_cross_entropy(p_s.clamp(1e-5, 1 - 1e-5), p_t.clamp(0, 1), reduction="none")
            loss = loss + args.distill * (bce * frames).sum() / frames.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        losses.append(float(loss))
        if step % 50 == 0:
            record({"step": step, "loss": round(float(np.mean(losses[-50:])), 4), "lr": sched.get_last_lr()[0],
                    "sec": round(time.time() - started)})
        if step % args.eval_every == 0 or step == args.steps:
            record({"step": step, **{f"cer_w{w}": evaluate(model, valid, vocab, w) for w in (32, None)}})
            torch.save({"state_dict": model.state_dict(), "step": step, "args": vars(args)}, OUT / f"{args.name}.pt")
        if step >= args.steps:
            break


if __name__ == "__main__":
    main()
