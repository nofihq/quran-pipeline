"""Run the subtitle engine (scripts/v2/engine.py) in its own environment, kept warm for a run."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import db

ROOT = db.ROOT
PY = ROOT / ".venv" / "bin" / "python"
ENGINE = ROOT / "scripts" / "v2" / "engine.py"
NO_PASSAGE = "no passage aligned"


class EngineFault(RuntimeError):
    """The engine could not finish (machine fault); the item is tried again later."""


class CaptionFault(EngineFault):
    """The caption judge failed: the machine's fault, whatever the post is."""


WORKER = ROOT / "scripts" / "flow" / "engine_worker.py"
JOB_SECONDS = 300      # the slowest real post measured took 57 s with two engines on one GPU
_worker: subprocess.Popen | None = None


def _start() -> subprocess.Popen:
    global _worker
    if _worker is None or _worker.poll() is not None:
        _worker = subprocess.Popen([str(PY), str(WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.DEVNULL, text=True, cwd=ROOT)
    return _worker


def stop() -> None:
    """End the warm engine (its GPU memory is freed); the next run() starts a new one."""
    global _worker
    if _worker is not None:
        try:
            _worker.stdin.close()
            _worker.wait(20)
        except (OSError, subprocess.TimeoutExpired):
            _worker.kill()
            _worker.wait()
        _worker.stdout.close()
        _worker = None


def _kill() -> None:
    global _worker
    if _worker is not None:
        _worker.kill()
        _worker.wait()
        _worker.stdout.close()
        _worker.stdin.close()
        _worker = None


def _ask(request: dict, timeout: int = JOB_SECONDS) -> dict:
    """One request to the warm worker. One that runs past `timeout`, or a worker that
    fails, is an EngineFault: the worker is replaced and the post is tried again later."""
    import select
    w = _start()
    try:
        w.stdin.write(json.dumps(request) + "\n")
        w.stdin.flush()
        ready, _, _ = select.select([w.stdout], [], [], timeout)
        line = w.stdout.readline() if ready else ""
    except OSError as e:
        _kill()
        raise EngineFault(f"engine worker failed: {e}") from e
    if not line:
        _kill()
        raise EngineFault(f"no engine result after {timeout} s" if not ready else "engine worker died")
    answer = json.loads(line)
    if "error" in answer:
        _kill()                       # a fresh process for the next post, in case the GPU state is bad
        raise EngineFault(answer["error"])
    return answer


def describe(pictures: list[str]) -> list[float]:
    """How surely each picture shows lettering laid over a video (captions.py)."""
    try:
        return _ask({"lettering": pictures})["scores"] if pictures else []
    except EngineFault as e:
        raise CaptionFault(str(e)) from e


def run(audio: Path, out: Path, timeout: int = JOB_SECONDS) -> dict:
    """One engine job; see `_ask`."""
    _ask({"audio": str(audio), "out": str(out)}, timeout)
    if not (out / "job.json").exists():
        _kill()
        raise EngineFault("engine wrote no job")
    job = json.loads((out / "job.json").read_text(encoding="utf-8"))
    quality = json.loads((out / "quality.json").read_text(encoding="utf-8"))
    meta = json.loads((out / "metadata.json").read_text(encoding="utf-8")) if (out / "metadata.json").exists() else {}
    alignment = json.loads((out / "alignment.json").read_text(encoding="utf-8")) \
        if (out / "alignment.json").exists() else {}
    if job.get("fault") or job.get("degradedChecks"):
        _kill()
        raise EngineFault(str(job.get("fault") or job["degradedChecks"]))
    if job.get("status") != quality.get("status") or job.get("status") not in ("hold", "pass"):
        raise EngineFault("inconsistent quality verdict")
    if job["status"] == "pass":
        import media
        if (quality.get("issues") or not meta.get("verses") or not alignment.get("cards")
                or not alignment.get("words") or len(alignment["cards"]) != quality.get("cards")
                or media.sha256(out / "subtitles.ass") != job.get("subtitlesSha256")
                or media.sha256(audio) != job.get("sha256")):
            raise EngineFault("incomplete or mismatched approved job")
    return {"status": job["status"], "issues": quality.get("issues", []), "verses": meta.get("verses", []),
            "similarity": (quality.get("phonetic") or {}).get("similarity"),
            "words": alignment.get("words", []), "cards": alignment.get("cards", []), "duration": job.get("duration"), "job": job}


# On the initial 105 holds, music, nasheeds and sermons scored 0.00–0.54
# and real recitations at least 0.59. Strong reverb can defeat this heuristic.
NOT_QURAN_SIMILARITY = 0.5
# Songs under scenery reached 0.70 on 2026-12-22, more than some held recitations (0.54-0.62), so on
# an account that posts scenery a held clip needs a better match than that to count as Quran.
SCENERY_SIMILARITY = 0.75


def no_recitation(result: dict, scenery: bool = False) -> bool:
    """The engine found no Quran passage at all (music, silence, other speech)."""
    # A poor global score can hide a clear run in a second reading of
    # reverberant speech. Keep it for review without changing its verdict.
    if result["status"] != "hold" or result.get("job", {}).get("reviewWordRun"):
        return False
    sim = result.get("similarity")
    return any(i.startswith(NO_PASSAGE) for i in result["issues"]) \
        or (sim is not None and sim < (SCENERY_SIMILARITY if scenery else NOT_QURAN_SIMILARITY))
