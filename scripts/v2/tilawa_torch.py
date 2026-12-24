#!/usr/bin/env python3
"""PyTorch rebuild of the pinned Tilawa FastConformer CTC model.

The released model is an ONNX graph with 4-bit (MatMulNBits) linear weights and
int8 convolution weights. This module rebuilds the same network (NeMo
FastConformer: mel preprocessor, 8x depthwise-striding subsampling, 17
conformer layers with relative-position attention, CTC head) and loads the
dequantised weights straight from that graph, so the network can be inspected
layer by layer, run on the GPU, fine-tuned, and exported again as one model.

Parity with the ONNX graph is checked by `--check` (the ONNX graph quantises
activations dynamically, so outputs agree closely, not bit-exactly).

  .venv/bin/python scripts/v2/tilawa_torch.py --check AUDIO
"""
from __future__ import annotations

import argparse
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
ONNX_PATH = ROOT / "models/tilawa-v0.2.0/fastconformer_full_mixed.onnx"
D, HEADS, LAYERS, FF, KERNEL = 512, 8, 17, 2048, 9


class Preprocessor(nn.Module):
    """NeMo AudioToMelSpectrogramPreprocessor as exported: pre-emphasis 0.97,
    512-point DFT of a 400-sample window every 160 samples (zero padded by 256 on
    both sides), magnitude squared, 80 mel bands, log(x + 2^-24), per-feature
    normalisation over the valid frames (unbiased std + 1e-5)."""

    def __init__(self):
        super().__init__()
        self.register_buffer("window", torch.zeros(512))
        self.register_buffer("mel", torch.zeros(80, 257))

    def forward(self, audio: torch.Tensor, length: torch.Tensor):
        b, n = audio.shape
        idx = torch.arange(n, device=audio.device)[None]
        audio = torch.where(idx < length[:, None], audio, torch.zeros_like(audio))
        audio = torch.cat([audio[:, :1], audio[:, 1:] - 0.97 * audio[:, :-1]], 1)
        audio = F.pad(audio, (256, 256))
        frames = audio.unfold(1, 512, 160) * self.window  # b, t, 512
        spec = torch.fft.rfft(frames, n=512).abs() ** 2  # b, t, 257
        feats = torch.log(spec @ self.mel.T + 2 ** -24).transpose(1, 2)  # b, 80, t
        frames_len = torch.div(length, 160, rounding_mode="floor") + 1
        valid = (torch.arange(feats.shape[2], device=audio.device)[None] < frames_len[:, None])[:, None]
        count = frames_len[:, None, None].to(feats.dtype)
        mean = torch.where(valid, feats, torch.zeros_like(feats)).sum(2, keepdim=True) / count
        var = (torch.where(valid, feats - mean, torch.zeros_like(feats)) ** 2).sum(2, keepdim=True) / (count - 1)
        feats = (feats - mean) / (torch.nan_to_num(var.sqrt()) + 1e-5)
        return torch.where(valid, feats, torch.zeros_like(feats)), frames_len


class Subsampling(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv0 = nn.Conv2d(1, 256, 3, 2, 1)
        self.conv2 = nn.Conv2d(256, 256, 3, 2, 1, groups=256)
        self.conv3 = nn.Conv2d(256, 256, 1)
        self.conv5 = nn.Conv2d(256, 256, 3, 2, 1, groups=256)
        self.conv6 = nn.Conv2d(256, 256, 1)
        self.out = nn.Linear(256 * 10, D)

    def forward(self, feats, length):
        x = feats.transpose(1, 2)[:, None]  # b, 1, t, 80
        x = F.relu(self.conv0(x))
        x = F.relu(self.conv3(self.conv2(x)))
        x = F.relu(self.conv6(self.conv5(x)))
        b, c, t, f = x.shape
        x = self.out(x.transpose(1, 2).reshape(b, t, c * f))
        for _ in range(3):
            length = torch.div(length + 2 - 3, 2, rounding_mode="floor") + 1
        return x, length


class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear1 = nn.Linear(D, FF)
        self.linear2 = nn.Linear(FF, D)

    def forward(self, x):
        return self.linear2(F.silu(self.linear1(x)))


class RelAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.dk = D // HEADS
        self.linear_q, self.linear_k, self.linear_v, self.linear_out = (nn.Linear(D, D) for _ in range(4))
        self.linear_pos = nn.Linear(D, D, bias=False)
        self.pos_bias_u = nn.Parameter(torch.zeros(HEADS, self.dk))
        self.pos_bias_v = nn.Parameter(torch.zeros(HEADS, self.dk))

    def forward(self, x, pos, mask):
        b, t, _ = x.shape
        q = self.linear_q(x).view(b, t, HEADS, self.dk)
        k = self.linear_k(x).view(b, t, HEADS, self.dk).transpose(1, 2)
        v = self.linear_v(x).view(b, t, HEADS, self.dk).transpose(1, 2)
        p = self.linear_pos(pos).view(1, -1, HEADS, self.dk).transpose(1, 2)
        ac = (q + self.pos_bias_u).transpose(1, 2) @ k.transpose(2, 3)
        bd = (q + self.pos_bias_v).transpose(1, 2) @ p.transpose(2, 3)  # b, h, t, 2t-1
        bd = F.pad(bd, (1, 0)).view(b, HEADS, -1, t)[:, :, 1:].view(b, HEADS, t, -1)[..., :t]
        scores = (ac + bd) / math.sqrt(self.dk)
        if mask is not None:
            scores = scores.masked_fill(mask[:, None], -10000.0)
        attn = torch.softmax(scores, -1)
        if mask is not None:
            attn = attn.masked_fill(mask[:, None], 0.0)
        return self.linear_out((attn @ v).transpose(1, 2).reshape(b, t, D))


class ConvModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.pointwise_conv1 = nn.Conv1d(D, 2 * D, 1)
        self.depthwise_conv = nn.Conv1d(D, D, KERNEL, padding=KERNEL // 2, groups=D)  # batch norm folded in
        self.pointwise_conv2 = nn.Conv1d(D, D, 1)

    def forward(self, x, pad):
        x = self.pointwise_conv1(x.transpose(1, 2))
        x = F.glu(x, dim=1)
        if pad is not None:
            x = x.masked_fill(pad[:, None], 0.0)
        x = F.silu(self.depthwise_conv(x))
        return self.pointwise_conv2(x).transpose(1, 2)


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        names = ["norm_feed_forward1", "norm_self_att", "norm_conv", "norm_feed_forward2", "norm_out"]
        for name in names:
            setattr(self, name, nn.LayerNorm(D, eps=1e-5))
        self.feed_forward1, self.feed_forward2 = FeedForward(), FeedForward()
        self.self_attn = RelAttention()
        self.conv = ConvModule()

    def forward(self, x, pos, mask, pad):
        x = x + 0.5 * self.feed_forward1(self.norm_feed_forward1(x))
        x = x + self.self_attn(self.norm_self_att(x), pos, mask)
        x = x + self.conv(self.norm_conv(x), pad)
        x = x + 0.5 * self.feed_forward2(self.norm_feed_forward2(x))
        return self.norm_out(x)


class Tilawa(nn.Module):
    def __init__(self, vocab: int = 1025):
        super().__init__()
        self.preprocessor = Preprocessor()
        self.pre_encode = Subsampling()
        self.layers = nn.ModuleList(Layer() for _ in range(LAYERS))
        self.register_buffer("pe", torch.zeros(1, 9999, D))
        self.ctc = nn.Conv1d(D, vocab, 1)

    def encode(self, audio, length, attn_window: int | None = None, upto: int | None = None, feat_aug=None):
        """Encoder states (b, t, 512) and frame lengths. `attn_window` limits
        self-attention to +-window frames (None = full context).
        `upto` stops after that many layers; `feat_aug` (training only) edits the
        normalised mel features before subsampling."""
        feats, flen = self.preprocessor(audio, length)
        if feat_aug is not None:
            feats = feat_aug(feats, flen)
        x, tlen = self.pre_encode(feats, flen)
        x = x * math.sqrt(D)
        t = x.shape[1]
        pos = self.pe[:, 5000 - t:5000 + t - 1]
        valid = torch.arange(t, device=x.device)[None] < tlen[:, None]
        mask = ~(valid[:, :, None] & valid[:, None, :])
        if attn_window is not None:
            idx = torch.arange(t, device=x.device)
            mask = mask | ((idx[None, :] - idx[:, None]).abs() > attn_window)[None]
        pad = ~valid
        for i, layer in enumerate(self.layers):
            if upto is not None and i >= upto:
                break
            x = layer(x, pos, mask, pad)
        return x, tlen

    def forward(self, audio, length, attn_window: int | None = None, feat_aug=None):
        x, tlen = self.encode(audio, length, attn_window, feat_aug=feat_aug)
        return torch.log_softmax(self.ctc(x.transpose(1, 2)).transpose(1, 2), -1), tlen


# --------------------------------------------------------------------------- weight loading

def _dequant_nbits(q4: np.ndarray, scales: np.ndarray, k: int) -> np.ndarray:
    n, blocks, blob = q4.shape
    lo, hi = q4 & 0x0F, q4 >> 4
    vals = np.stack([lo, hi], -1).reshape(n, blocks, blob * 2).astype(np.float32) - 8.0
    w = vals * scales.reshape(n, blocks, 1)
    return w.reshape(n, blocks * blob * 2)[:, :k]


def _onnx_weights() -> dict[str, np.ndarray]:
    """Dequantised float weights keyed by module path, read from the ONNX graph."""
    import onnx
    from onnx import numpy_helper

    graph = onnx.load(str(ONNX_PATH)).graph
    init = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
    for node in graph.node:
        if node.op_type == "Constant" and node.attribute and node.attribute[0].type == 4:
            init.setdefault(node.output[0], numpy_helper.to_array(node.attribute[0].t))
    out: dict[str, np.ndarray] = {}
    for node in graph.node:
        name = node.name
        if node.op_type == "MatMulNBits":
            attrs = {a.name: a.i for a in node.attribute}
            module = name.strip("/").replace("/MatMul_Q4", "").replace("/", ".")
            out[module + ".weight"] = _dequant_nbits(init[node.input[1]], init[node.input[2]], attrs["K"])
        elif node.op_type == "ConvInteger":
            wq, wzp = init[node.input[1]].astype(np.float32), init[node.input[3]].astype(np.float32)
            scale_name = node.input[1].replace("_quantized", "_scale")
            module = name.strip("/").replace("/Conv_quant", "").replace("/", ".")
            out[module + ".weight"] = (wq - wzp) * init[scale_name]
            bias_add = next(n for n in graph.node if n.name.endswith("_bias_add") and n.name.startswith(name.replace("Conv_quant", "")))
            reshape = next(n for n in graph.node if n.output[0] == bias_add.input[1])
            out[module + ".bias"] = init[reshape.input[0]]
        elif node.op_type == "MatMul" and name == "/preprocessor/featurizer/MatMul_2":
            out["mel"] = init[node.input[0]][0]
        elif node.op_type == "Pad" and name == "/preprocessor/featurizer/Pad_1":
            out["window"] = np.pad(init[node.input[0]], (56, 56))
        elif node.op_type == "Slice" and name == "/encoder/pos_enc/Slice":
            out["pe"] = init[node.input[0]]
    for key, value in init.items():
        if key.startswith(("encoder.", "ctc_decoder.")) and not any(s in key for s in ("_quantized", "_scale", "_zero_point")):
            out[key] = value
    return out


def _map_name(key: str) -> str | None:
    key = key.replace("encoder.pre_encode.conv.conv.", "pre_encode.conv").replace("encoder.pre_encode.conv.", "pre_encode.conv")
    key = key.replace("encoder.pre_encode.", "pre_encode.").replace("encoder.layers.", "layers.")
    key = key.replace("ctc_decoder.decoder_layers.decoder_layers.0.", "ctc.").replace("ctc_decoder.decoder_layers.0.", "ctc.")
    if key in ("mel", "window"):
        return "preprocessor." + key
    return key


@lru_cache(None)
def load(device: str = "cuda") -> Tilawa:
    model = Tilawa()
    state = model.state_dict()
    loaded = {}
    for key, value in _onnx_weights().items():
        name = _map_name(key)
        if name not in state:
            continue
        tensor = torch.from_numpy(np.ascontiguousarray(value)).float()
        if tensor.shape != state[name].shape:
            tensor = tensor.reshape(state[name].shape)
        loaded[name] = tensor
    missing = [k for k in state if k not in loaded]
    if missing:
        raise RuntimeError(f"weights missing from the ONNX graph: {missing[:8]} (+{len(missing) - 8})")
    model.load_state_dict(loaded)
    return model.to(device).eval()


@lru_cache(None)
def load_checkpoint(name: str, device: str = "cuda") -> Tilawa:
    """A fine-tuned checkpoint from models/quranpipeline-aligner/NAME.pt."""
    model = Tilawa()
    state = torch.load(ROOT / "models/quranpipeline-aligner" / f"{name}.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(state["state_dict"])
    return model.to(device).eval()


def logprobs(audio: np.ndarray, device: str = "cuda", attn_window: int | None = None,
             checkpoint: str | None = None) -> np.ndarray:
    model = load_checkpoint(checkpoint, device) if checkpoint else load(device)
    with torch.inference_mode():
        x = torch.from_numpy(audio)[None].to(device)
        lp, _ = model(x, torch.tensor([len(audio)], device=device), attn_window)
    return lp[0].double().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    import align
    audio = align.decode(args.check)
    ref = align.posteriors(audio)
    got = logprobs(audio, args.device)
    print("frames", ref.shape, got.shape)
    p, q = np.exp(ref), np.exp(got)
    print("mean |dp|", np.abs(p - q).mean(), "max |dp|", np.abs(p - q).max())
    print("argmax agreement", (ref.argmax(1) == got.argmax(1)).mean())
    print("onnx greedy :", " ".join(w for w, *_ in align.greedy_words(ref)))
    print("torch greedy:", " ".join(w for w, *_ in align.greedy_words(got)))


if __name__ == "__main__":
    main()
