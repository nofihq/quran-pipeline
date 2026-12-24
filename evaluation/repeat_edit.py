"""Repeats, checked both ways on passing clips. One copy of a repeated phrase of 1-4 words is
removed, or replaced by background or by English talk: it must not be shown. A phrase is
played twice: both copies must be shown. A hold is safe.

  .venv/bin/python evaluation/repeat_edit.py OUT.jsonl BASE_RUN [PER_KIND]
"""
import collections
import json
import random
import sys
import tempfile
from pathlib import Path

sys.path[:0] = ["scripts/v2", "evaluation"]
import numpy as np

import battery as B
import engine as E

SR, rng = 16000, random.Random(16)
TALK = ("hbo.amin-7473573165759843606", 0.0, 3.2)     # an English intro
base = B.load(sys.argv[2])
want = int(sys.argv[3]) if len(sys.argv) > 3 else 30
clips = {i: r for s in ("run_all", "unseen", "hist", "pool", "fresh") for i, r in base[s].items()}


def repeats(W):
    """(start of the earlier copy, start of the later copy, words) of adjacent repeated phrases."""
    ids = [tuple(w[:2]) for w in W]
    return [(i, i + n, n) for n in range(1, 5) for i in range(1, len(W) - 2 * n)
            if ids[i:i + n] == ids[i + n:i + 2 * n] and not any(k.startswith("formula") for k, _ in ids[i:i + 2 * n])
            and (n == 1 or len(set(ids[i:i + n])) == n)]


def cases():
    rep, plain = [], []
    for i, r in clips.items():
        if r["status"] != "pass" or r["duration"] > 90:
            continue
        found = repeats(r["words"])
        if found:
            rep.append((i, rng.choice(found)))
        n, W = rng.randint(1, 4), r["words"]
        at = [a for a in range(2, len(W) - n - 2) if len({w[0] for w in W[a - 1:a + n + 1]}) == 1
              and [w[1] for w in W[a - 1:a + n + 1]] == list(range(W[a - 1][1], W[a - 1][1] + n + 2))]
        if at:
            a = rng.choice(at)
            plain.append((i, (a, a, n)))
    rng.shuffle(rep)
    rng.shuffle(plain)
    for kind in ("close", "quiet", "talk"):
        yield from ((kind, i, c) for i, c in rep[:want])
    yield from (("twice", i, c) for i, c in plain[:want])


middle = lambda x, y: (x[3] + y[2]) / 2
moved = lambda ws, d: [[w[0], w[1], w[2] + d] for w in ws]
count, out = collections.Counter(), open(sys.argv[1], "w")
talk = B.decode(B.ROOT / clips[TALK[0]]["input"])[int(TALK[1] * SR):int(TALK[2] * SR)]
with tempfile.TemporaryDirectory() as tmp:
    for kind, i, (first, later, n) in cases():
        W, audio = clips[i]["words"], B.decode(B.ROOT / clips[i]["input"])
        k = rng.choice([first, later])
        a, z = middle(W[k - 1], W[k]), middle(W[k + n - 1], W[k + n])
        head, copy, tail = audio[:int(a * SR)], audio[int(a * SR):int(z * SR)], audio[int(z * SR):]
        if kind == "twice":
            made = np.concatenate([head, copy, copy, tail])
            truth = moved(W[:k + n], 0) + moved(W[k:], z - a)
        else:
            truth = moved(W[:k], 0) + moved(W[k + n:], a - z if kind == "close" else 0)
            if kind == "close":
                made = np.concatenate([head, tail])
            else:
                env = np.convolve(audio ** 2, np.ones(4800), "valid")[::160]
                q = int(env.argmin()) * 160
                fill = audio[q:q + 4800] if kind == "quiet" else talk * (copy.std() + 1e-6) / (talk.std() + 1e-6)
                made = np.concatenate([head, np.resize(fill, len(copy)), tail])
        p = Path(tmp) / "c.wav"
        B.write_wav(p, np.clip(made, -1, 1).astype(np.float32))
        res = E.run(p, None)
        shown = [w for w in B.words_of(res)]
        same = [w[:2] for w in shown] == [w[:2] for w in truth]
        verdict = "hold" if res["job"]["status"] != "pass" else "right" if same else \
            "EXTRA" if B.timeline_leak(shown, truth) else "fewer"
        count[kind, verdict] += 1
        out.write(json.dumps(dict(kind=kind, id=i, at=round(a, 2), secs=round(z - a, 2), words=[w[:2] for w in W[k:k + n]],
                                  verdict=verdict, by=res["alignment"].get("recoveredBy"), gaps=res["alignment"].get("gaps"),
                                  issues=[x[:160] for x in res["quality"]["issues"]]), ensure_ascii=False) + "\n")
        out.flush()
for k, v in sorted(count.items()):
    print(*k, v)
