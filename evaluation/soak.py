#!/usr/bin/env python3
"""Long unattended run: one process takes every real battery video in random order, with broken
files mixed in, runs the engine and the full-quality render, and records what the process holds.

  .venv/bin/python evaluation/soak.py OUT_DIR --hours 6 [--seed 1] [--no-render]

log.jsonl gets a line per job. A problem is: an exception, a broken file that passes or is called a
machine fault, a real video whose status or words differ from battery run --ref, a failed render,
or a file left behind. Renders are checked, then deleted.
"""
import argparse
import json
import os
import random
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts/v2"), str(ROOT / "evaluation")]
import battery as B  # noqa: E402

REAL = ("run_all", "unseen", "hist", "pool", "fresh", "final")


def broken(source: Path, d: Path) -> list[Path]:
    """Files an account could really hand over, none of which may pass."""
    data = source.read_bytes()
    made = {"empty.mp4": b"", "text.mp4": b"<html>not found</html>" * 50, "half.mp4": data[:len(data) // 2],
            "tail.mp4": data[len(data) // 2:]}
    for name, content in made.items():
        (d / name).write_bytes(content)
    ff = lambda *a: subprocess.run(["ffmpeg", "-nostdin", "-y", "-v", "error", *map(str, a)], check=True)
    ff("-i", source, "-an", "-c", "copy", d / "no audio.mp4")
    ff("-i", source, "-af", "volume=0", "-c:v", "copy", d / "silent.mp4")
    ff("-i", source, "-t", "0.5", d / "short.mp4")
    ff("-i", source, "-af", "areverse", "-c:v", "copy", d / "backwards.mp4")
    ff("-stream_loop", "40", "-i", source, "-c", "copy", "-t", "500", d / "long.mp4")
    ff("-f", "lavfi", "-i", "color=c=black:s=108x192:d=20", "-f", "lavfi", "-i", "anoisesrc=d=20:a=0.3", "-shortest", d / "noise.mp4")
    return [*sorted(d.iterdir()), d / "missing.mp4"]


def state() -> dict:
    import torch
    status = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines())
    return {"rssMB": int(status["VmRSS"].split()[0]) // 1024, "threads": int(status["Threads"]),
            "files": len(os.listdir("/proc/self/fd")), "gpuMB": torch.cuda.memory_allocated() >> 20,
            "gpuReservedMB": torch.cuda.memory_reserved() >> 20,
            "children": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss // 1024}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--hours", type=float, default=6)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--ref", default="r61")
    ap.add_argument("--no-render", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    temp = args.out / "tmp"
    temp.mkdir(exist_ok=True)
    tempfile.tempdir = str(temp)      # so a file left behind is this run's
    E, rng = B.engine(), random.Random(args.seed)
    import render as R
    runs = B.load(args.ref)
    real = [(f"{s}/{i}", r) for s in REAL for i, r in runs[s].items()]
    bad_dir = args.out / "broken"
    shutil.rmtree(bad_dir, ignore_errors=True)
    bad_dir.mkdir()
    bad = broken(B.ROOT / next(r for i, r in real if r["status"] == "pass" and 20 < r["duration"] < 40)["input"], bad_dir)
    end, n, problems, rendered, turn = time.time() + args.hours * 3600, 0, 0, set(), []
    job_dir = args.out / "job: it's [one], é"      # a path ffmpeg's filter syntax must escape
    with (args.out / "log.jsonl").open("a", encoding="utf-8") as log:
        while time.time() < end:
            if not turn:
                turn = rng.sample(real, len(real))
            name, ref = (None, None) if rng.random() < 0.1 else turn.pop()
            path = B.ROOT / ref["input"] if ref else rng.choice(bad)
            name = name or f"broken/{path.name}"
            t0, wrong, row = time.time(), [], {"n": n, "id": name}
            try:
                res = E.run(path, job_dir)
                job = res["job"]
                row.update(status=job["status"], fault=job["fault"], engine=round(time.time() - t0, 1), duration=job["duration"])
                if ref is None:
                    row["issues"] = res["quality"]["issues"]
                    if job["status"] != "hold" or bool(job["fault"]) != (path.name == "missing.mp4"):
                        wrong.append(f"a broken file gave {job['status']}, fault {job['fault']}")
                else:
                    words = [list(w) for w in B.words_of(res)]
                    if job["fault"] or (job["status"], words) != (ref["status"], ref["words"]):
                        wrong.append(f"differs from {args.ref}: {job['status']} {job['fault']}")
                    if job["status"] == "pass" and not args.no_render and name not in rendered:
                        t1 = time.time()
                        report = R.render(job_dir, job_dir / "render.mp4")
                        row["render"] = round(time.time() - t1, 1)
                        rendered.add(name)
                        if report["status"] != "pass":
                            wrong.append(f"render: {report['problems']}")
            except BaseException as e:
                wrong.append(f"{type(e).__name__}: {e}"[:500])
                if isinstance(e, KeyboardInterrupt):
                    raise
            left = [p.name for p in temp.iterdir()] + [p.name for p in job_dir.parent.glob(".*")] + \
                [p.name for p in job_dir.glob(".*")] if job_dir.exists() else []
            if n == 0:
                once = set(left)      # a library's own folder, made once per process
            if new := [x for x in left if x not in once]:
                wrong.append(f"left behind: {new[:5]}")
            n, problems = n + 1, problems + bool(wrong)
            row.update(state(), problems=wrong)
            log.write(json.dumps(row, ensure_ascii=False) + "\n")
            log.flush()
            if wrong:
                print(name, wrong, flush=True)
    shutil.rmtree(job_dir, ignore_errors=True)
    print(f"{n} jobs, {len(rendered)} videos rendered, {problems} with a problem", flush=True)


if __name__ == "__main__":
    main()
