"""Train and test the judge that tells text laid over a video from text in the scene
(scripts/flow/captions.py). Prints the test, then writes config/caption_judge.json.

    .venv/bin/python evaluation/train_caption_judge.py

The examples (local only, not in the repository) are CLIP descriptions of the picture
around each find of the text detector, one row per find:

  real   posts of the followed accounts, checked by eye. A clean clip's finds are all
         scenery. A captioned clip's finds are a mix, so only those the judge itself takes
         for captions are used, starting from a first fit.
  drawn  captions, handles and single words in many fonts, sizes, colours and strengths,
         drawn on clean clips; each find is labelled by whether letters were drawn there.

A clip counts as captioned when two frames score at least captions.SURE. The test always
leaves whole accounts out of training.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "flow"))
import captions  # noqa: E402

DATA = ROOT / "incoming" / "training" / "caption_judge" / "embeddings.npz"
DRAWN_WEIGHT = 0.35
STRENGTH = 0.1                  # inverse of the weight decay
FOLDS = 6


def fit(X, y, w):
    """Weighted logistic regression by Newton steps; returns (weights, bias)."""
    w = w.copy()
    w[y == 1] *= w[y == 0].sum() / w[y == 1].sum()
    w *= len(w) / w.sum()
    mean = X.mean(0)
    Z = np.c_[(X - mean) * 10, np.ones(len(X))]
    decay = np.r_[np.ones(X.shape[1]), 0] / STRENGTH
    b = np.zeros(Z.shape[1])
    for _ in range(40):
        p = 1 / (1 + np.exp(-Z @ b))
        step = np.linalg.solve((Z * (w * p * (1 - p) + 1e-9)[:, None]).T @ Z + np.diag(decay + 1e-9), Z.T @ (w * (p - y)) + decay * b)
        b -= step
        if abs(step).max() < 1e-6:
            break
    return b[:-1] * 10, float(b[-1] - mean @ (b[:-1] * 10))


def predict(model, X):
    return 1 / (1 + np.exp(-(X @ model[0] + model[1])))


def train(d, rows):
    X, y, real, clip = d["X"][rows], d["label"][rows], d["source"][rows] == "real", d["clip"][rows]
    names, group = np.unique(np.char.add(np.where(real, "r", "d"), clip), return_inverse=True)
    use = np.ones(len(y), bool)
    for round_ in range(5):
        if round_:
            p = predict(model, X)
            top = np.zeros(len(names))
            np.maximum.at(top, group, p)
            use = ~(real & (y == 1)) | (p >= np.minimum(0.5, top[group]))
        size = np.bincount(group[use], minlength=len(names))
        w = np.where(real, 1 / np.maximum(size[group], 1), DRAWN_WEIGHT)
        model = fit(X[use], y[use], w[use])
    return model


def main() -> None:
    d = {k: v for k, v in np.load(DATA).items()}
    d["X"] = d["X"].astype(np.float64)
    accounts = np.unique(d["account"])
    np.random.default_rng(3).shuffle(accounts)
    clips, drawn = {}, []
    for f in range(FOLDS):
        out = np.isin(d["account"], accounts[f::FOLDS])
        model = train(d, ~out)
        p = predict(model, d["X"])
        for i in np.flatnonzero(out & (d["source"] == "real")):
            best = clips.setdefault((d["clip"][i], int(d["label"][i])), {})
            best[d["frame"][i]] = max(best.get(d["frame"][i], 0), p[i])
        drawn += p[out & (d["source"] == "drawn") & (d["label"] == 1)].tolist()
    two = {k: sorted(v.values(), reverse=True)[1] if len(v) > 1 else 0.0 for k, v in clips.items()}
    captioned, clean = [v for k, v in two.items() if k[1]], [v for k, v in two.items() if not k[1]]
    print(f"accounts left out of training: {len(captioned)} captioned clips score {min(captioned):.2f} or more, "
          f"{len(clean)} clean ones {max(clean):.2f} or less; {np.mean(np.array(drawn) >= captions.SURE):.1%} of drawn letters seen")
    weights, bias = train(d, np.ones(len(d["label"]), bool))
    captions.JUDGE.write_text(json.dumps({"model": "openai/clip-vit-large-patch14", "bias": round(bias, 4),
                                          "weights": [round(float(v), 4) for v in weights]}) + "\n", encoding="utf-8")
    print("wrote", captions.JUDGE.relative_to(ROOT))


if __name__ == "__main__":
    main()
