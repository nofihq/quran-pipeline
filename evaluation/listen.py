"""Listen to a clip (or a time range of it) with a local general-purpose ASR.

A diagnostic ear for development: Whisper large-v3 (local, cached, GPU) hears
music-backed and non-Arabic speech that the Quran-specific models cannot
(an English intro, a word under a reverb pad). Its Arabic is NOT canonical
text and it can hallucinate ("subscribe to the channel") or complete a famous
phrase from memory, so it is evidence for a human or a test, never subtitles.

    .venv/bin/python evaluation/listen.py VIDEO [START END]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "v2"))
import align as A  # noqa: E402

MODEL = "large-v3"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("media", type=Path)
    ap.add_argument("start", type=float, nargs="?", default=0.0)
    ap.add_argument("end", type=float, nargs="?")
    ap.add_argument("--device", default="cuda", help="cuda (float16) or cpu (int8); no silent fallback")
    args = ap.parse_args()
    if args.start < 0 or (args.end is not None and args.end <= args.start):
        ap.error("need 0 <= START < END")
    from faster_whisper import WhisperModel
    compute = "float16" if args.device == "cuda" else "int8"
    model = WhisperModel(MODEL, device=args.device, compute_type=compute, local_files_only=True)  # never downloads
    audio = A.decode(args.media)
    end = min(args.end if args.end is not None else len(audio) / 16000, len(audio) / 16000)
    if end <= args.start:
        sys.exit(f"range {args.start}-{end} is outside the {len(audio) / 16000:.2f} s clip")
    piece = audio[int(args.start * 16000):int(end * 16000)].astype(np.float32)
    print(f"{args.media.name} {args.start:.2f}-{end:.2f}s  model=whisper-{MODEL} device={args.device}/{compute}")
    for lang in ("ar", None):
        t = time.time()
        segs, info = model.transcribe(piece, language=lang, beam_size=5, word_timestamps=True,
                                      condition_on_previous_text=False, vad_filter=False)
        words = [w for s in segs for w in s.words]
        print(f"  [{info.language} p={info.language_probability:.2f} {time.time() - t:.1f}s]",
              " ".join(f"{w.word.strip()}@{args.start + w.start:.2f}" for w in words))


if __name__ == "__main__":
    main()
