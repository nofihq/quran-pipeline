"""Voice fingerprints of recitations (run with the engine's .venv).

Reads a JSON list of audio paths on stdin and prints one JSON line per path:
{"path", "voice": 192 numbers, "device"} or {"path", "error"}. The model is
speechbrain/spkrec-ecapa-voxceleb (Apache-2.0), revision 0f99f2d0, kept in
models/ecapa-voxceleb. Used only to compare voices with each other: it knows no names.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
MODEL = Path(__file__).resolve().parents[2] / "models" / "ecapa-voxceleb"
SHA256 = "0575cb64845e6b9a10db9bcb74d5ac32b326b8dc90352671d345e2ee3d0126a2"   # embedding_model.ckpt
SR, WINDOW, WINDOWS = 16000, 8, 10       # up to ten 8 s windows, averaged


def windows(x: np.ndarray) -> np.ndarray:
    w = SR * WINDOW
    cut = [x[i:i + w] for i in range(0, len(x), w)][:WINDOWS]
    cut = [c for c in cut if len(c) > w // 2] or [np.resize(x, w)]
    return np.stack([np.pad(c, (0, w - len(c))) for c in cut])


def main() -> None:
    out = sys.stdout
    sys.stdout = sys.stderr
    paths = json.load(sys.stdin)
    import torch
    from speechbrain.lobes.features import Fbank
    from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN
    if hashlib.sha256((MODEL / "embedding_model.ckpt").read_bytes()).hexdigest() != SHA256:
        raise SystemExit(f"{MODEL} does not hold the pinned model")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = ECAPA_TDNN(80, channels=[1024, 1024, 1024, 1024, 3072], kernel_sizes=[5, 3, 3, 3, 1],
                     dilations=[1, 2, 3, 4, 1], attention_channels=128, lin_neurons=192)
    net.load_state_dict(torch.load(MODEL / "embedding_model.ckpt", map_location="cpu", weights_only=True))
    net.to(device).eval()
    fbank = Fbank(n_mels=80).to(device)
    for path in paths:
        try:
            raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-map", "0:a:0", "-ac", "1",
                                  "-ar", str(SR), "-f", "f32le", "-"], check=True, capture_output=True, timeout=120).stdout
            x = np.frombuffer(raw, np.float32)
            if len(x) < SR or float(np.abs(x).max()) < 1e-4:
                raise ValueError("no usable sound")
            with torch.inference_mode():
                feats = fbank(torch.from_numpy(windows(x)).to(device))
                e = net(feats - feats.mean(1, keepdim=True)).squeeze(1).cpu().numpy()
            e /= np.linalg.norm(e, axis=1, keepdims=True)
            v = e.mean(0)
            row = {"path": path, "voice": [round(float(a), 6) for a in v / np.linalg.norm(v)], "device": device}
        except Exception as exc:  # noqa: BLE001 - one bad file must not stop the others
            row = {"path": path, "error": f"{type(exc).__name__}: {exc}"[:200]}
        out.write(json.dumps(row) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
