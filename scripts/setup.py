#!/usr/bin/env python3
"""Get a fresh clone ready to run: check the computer, make both Python environments,
download the pinned models and check every one of them.

  python3 scripts/setup.py                      # everything; safe to run again, it only does what is missing
  python3 scripts/setup.py --check              # look only, change nothing
  python3 scripts/setup.py --models-from DIR    # use models already on this computer (checked, then linked)

It installs nothing outside this folder, except the picture model, which goes to the
usual Hugging Face cache (~/.cache/huggingface). It never asks for a password.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
MANIFEST = json.loads((ROOT / "config" / "models.json").read_text(encoding="utf-8"))
PHONETICS = ROOT / "tools" / "quran-phonetics" / "deps"
ENVIRONMENTS = ((".venv", "requirements-engine.txt", "subtitle engine"),
                (".venv-flow", "requirements-flow.txt", "flow"))
NEEDS_GB = 25           # both environments 7, models 8, the flow's own storage 10
problems: list[str] = []


def good(text: str) -> None:
    print(f"  ok       {text}", flush=True)


def bad(text: str, fix: str) -> None:
    problems.append(text)
    print(f"  MISSING  {text}\n           {fix}", flush=True)


def note(text: str) -> None:
    print(f"  note     {text}", flush=True)


def out_of(cmd: list[str]) -> str | None:
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout if done.returncode == 0 else None


# ---- the computer ----

def check_computer() -> None:
    print("\nThis computer")
    if platform.system() == "Linux" and platform.machine() == "x86_64":
        good("Linux, 64-bit")
    else:
        bad(f"Linux on a 64-bit PC (this is {platform.system()} {platform.machine()})", "Nothing else has been tested.")
    filters, encoders = out_of(["ffmpeg", "-hide_banner", "-filters"]), out_of(["ffmpeg", "-hide_banner", "-encoders"])
    if filters is None or encoders is None or not shutil.which("ffprobe"):
        bad("ffmpeg and ffprobe", "sudo apt install ffmpeg")
    else:
        have = {line.split()[1] for line in (filters + encoders).splitlines() if len(line.split()) > 1}
        lacking = {"ass", "xfade", "maskedmerge", "colorbalance", "tpad", "libx264", "libopus"} - have
        if lacking:
            bad(f"a full ffmpeg (yours lacks {', '.join(sorted(lacking))})", "sudo apt install ffmpeg")
        else:
            good("ffmpeg")
    if any(Path(p).exists() for p in ("/opt/google/chrome/chrome", "/usr/bin/google-chrome")):
        good("Google Chrome")
    else:
        bad("Google Chrome (reads the accounts you follow, and posts)", "Install it from https://www.google.com/chrome/")
    if (ROOT / ".runtime/xvfb/root/usr/bin/Xvfb").exists() or shutil.which("Xvfb"):
        good("Xvfb")
    else:
        bad("Xvfb (keeps that Chrome off your screen)", "sudo apt install xvfb")
    gpu = out_of(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"])
    if gpu and gpu.strip():
        good(f"NVIDIA GPU: {gpu.strip().splitlines()[0]} (the engine used 4.3 GB; only a 12 GB card has been tested)")
    else:
        bad("an NVIDIA GPU with its driver", "The flow needs one: matching backgrounds by look has no CPU mode.")
    free = shutil.disk_usage(ROOT).free / 1e9
    if free >= NEEDS_GB:
        good(f"{free:.0f} GB free disk space")
    else:
        note(f"{free:.0f} GB free disk space; a fresh setup with a full library takes about {NEEDS_GB} GB")


# ---- Python ----

INSTALLED = """
import importlib.metadata as m, re, sys
name = lambda x: re.sub(r"[-_.]+", "-", x).lower()
where = {"path": [sys.argv[2]]} if len(sys.argv) > 2 else {}
have = {name(d.metadata["Name"]): d.version for d in m.distributions(**where)}
want = [l.split("==") for l in open(sys.argv[1]).read().split() if "==" in l]
print(" ".join(n for n, v in want if have.get(name(n)) != v))
"""


def lacking(python: Path, requirements: str, folder: Path | None = None) -> list[str]:
    """Packages of a requirements file that are absent or at another version."""
    got = out_of([str(python), "-c", INSTALLED, str(ROOT / requirements), *([str(folder)] if folder else [])])
    return ["everything"] if got is None else got.split()


def make_environment(folder: Path) -> bool:
    for python in ("python3.12", sys.executable):
        if out_of([python, "-c", "import sys, ensurepip; assert sys.version_info[:2] == (3, 12)"]) is not None:
            return subprocess.run([python, "-m", "venv", str(folder)]).returncode == 0
    if shutil.which("uv"):
        return subprocess.run(["uv", "venv", "--seed", "--python", "3.12", str(folder)]).returncode == 0
    return False


def set_up_python(check: bool) -> None:
    print("\nPython environments")
    for name, requirements, what in ENVIRONMENTS:
        python = ROOT / name / "bin" / "python"
        if not python.exists() and not check and not make_environment(ROOT / name):
            bad(f"{name}: Python 3.12", "sudo apt install python3.12 python3.12-venv   (or install uv)")
            continue
        install(python, requirements, f"{name} ({what})", None, check)
    engine = ROOT / ".venv" / "bin" / "python"
    if engine.exists():
        install(engine, "requirements-quran-phonetics.txt", "Quran phonetics", PHONETICS, check)
        if out_of([str(engine), "-c", "from PIL import features; assert features.check('raqm')"]) is None:
            bad("Arabic text shaping (raqm) in .venv's Pillow", "Install Pillow from its normal wheel, not from source.")
        cuda = out_of([str(engine), "-c", "import torch; print(torch.cuda.is_available())"])
        if cuda is None or "True" not in cuda:
            bad("the GPU, seen from .venv", "Check the NVIDIA driver; torch here is built for CUDA 12.1.")


def install(python: Path, requirements: str, what: str, folder: Path | None, check: bool) -> None:
    if missing := lacking(python, requirements, folder):
        if check:
            bad(f"{what}: {', '.join(missing[:6])}", "python3 scripts/setup.py")
            return
        print(f"  installing {what} ...", flush=True)
        target = ["--no-deps", "--upgrade", "--target", str(folder)] if folder else []
        subprocess.run([str(python), "-m", "pip", "install", "--quiet", "--disable-pip-version-check", *target,
                        "-r", str(ROOT / requirements)])
        if missing := lacking(python, requirements, folder):
            bad(f"{what}: {', '.join(missing[:6])}", "See the pip messages above.")
            return
    good(what)


# ---- models ----

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1 << 22):
            h.update(block)
    return h.hexdigest()


def right(path: Path, want: dict, quick: bool = False) -> bool:
    return path.is_file() and path.stat().st_size == want["bytes"] and (quick or sha256(path) == want["sha256"])


def download(url: str, dst: Path, want: dict) -> str | None:
    """Fetch one file beside its place, resuming an earlier try, and move it in only when its
    checksum is right. Returns what went wrong."""
    part = dst.with_name(dst.name + ".part")
    dst.parent.mkdir(parents=True, exist_ok=True)
    have = part.stat().st_size if part.exists() else 0
    if have > want["bytes"]:
        have = 0
    if have < want["bytes"]:
        request = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(request, timeout=60) as r, \
                    part.open("ab" if have and r.status == 206 else "wb") as f:
                shown = f.tell()
                while block := r.read(1 << 20):
                    f.write(block)
                    if f.tell() - shown > 250e6:
                        shown = f.tell()
                        print(f"    {dst.name}: {shown / 1e9:.1f} of {want['bytes'] / 1e9:.1f} GB", flush=True)
        except (OSError, urllib.error.URLError) as e:
            return f"download stopped ({e}); run setup again to continue it"
    if not right(part, want):
        size = part.stat().st_size
        if size >= want["bytes"]:
            part.unlink()
            return "its checksum is wrong, so it was thrown away"
        return f"only {size} of {want['bytes']} bytes came; run setup again to continue"
    part.replace(dst)
    return None


def set_up_models(check: bool, source: Path | None) -> None:
    print("\nModels" + (" (sizes only; a full run also checks every checksum)" if check else ""))
    for model in MANIFEST["models"]:
        size = sum(f["bytes"] for f in model["files"].values()) / 1e9
        label = f"{model['folder']} ({size:.2f} GB): {model['use']}"
        failed = []
        for name, want in model["files"].items():
            dst = MODELS / model["folder"] / name
            if right(dst, want, quick=check):
                continue
            if check:
                failed.append(name)
                continue
            if source and right(source / model["folder"] / name, want):
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.unlink(missing_ok=True)
                dst.symlink_to((source / model["folder"] / name).resolve())
                continue
            if not model["url"]:
                failed.append(name)
                continue
            print(f"  downloading {model['folder']}/{name} ...", flush=True)
            if error := download(model["url"] + name, dst, want):
                failed.append(f"{name}: {error}")
        if failed and not model["url"]:
            bad(f"{label}: {', '.join(failed)}", "Made by this project and not published yet, so it cannot be "
                "downloaded. No video can be made without them (docs/setup.md).")
        elif failed:
            bad(f"{label}: {'; '.join(failed)}", "python3 scripts/setup.py")
        else:
            if model.get("provenance") and not check:       # the engine records which version it used
                (MODELS / model["folder"] / "provenance.json").write_text(json.dumps(
                    {"repository": model["repository"], "revision": model["revision"], "license": model["licence"],
                     "files": model["files"]}, indent=2), encoding="utf-8")
            good(label)
    picture_model(check)
    sound_table(check, source)


FETCH = """
import json, sys
from huggingface_hub import hf_hub_download
m = json.loads(sys.argv[1])
for name in m["files"]:
    print(hf_hub_download(m["repository"], name, revision=m["revision"], local_files_only=sys.argv[2] == "look"))
"""


def picture_model(check: bool) -> None:
    clip = MANIFEST["huggingface_cache"]
    label = f"CLIP (1.71 GB): {clip['use']}"
    python = ROOT / ".venv" / "bin" / "python"
    paths = out_of([str(python), "-c", FETCH, json.dumps(clip), "look"])
    if paths is None and not check and python.exists():
        print("  downloading CLIP to the Hugging Face cache ...", flush=True)
        done = subprocess.run([str(python), "-c", FETCH, json.dumps(clip), "fetch"], stdout=subprocess.PIPE, text=True)
        paths = done.stdout if done.returncode == 0 else None
    if paths is None:
        bad(label, "python3 scripts/setup.py")
    elif all(right(Path(p), want, quick=check) for p, want in zip(paths.splitlines(), clip["files"].values())):
        good(label)
    else:
        bad(f"{label}: its checksum is wrong", f"Delete {Path(paths.splitlines()[0]).parents[2]} and run setup again.")


def sound_table(check: bool, source: Path | None) -> None:
    table = MANIFEST["built_here"]
    dst = MODELS / table["folder"] / table["file"]
    label = f"{table['folder']}: {table['use']}"
    if not right(dst, table, quick=check) and not check:
        if source and right(source / table["folder"] / table["file"], table):
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.unlink(missing_ok=True)
            dst.symlink_to((source / table["folder"] / table["file"]).resolve())
        elif (ROOT / ".venv/bin/python").exists():
            print("  building the table of sounds (about 10 minutes, once) ...", flush=True)
            subprocess.run([str(ROOT / ".venv/bin/python"), str(ROOT / "scripts/v2/phones.py"), "--build"], cwd=ROOT)
    if right(dst, table, quick=check):
        good(label)
    else:
        bad(label, "python3 scripts/setup.py")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="look only, change nothing")
    ap.add_argument("--models-from", type=Path, metavar="DIR", help="a models folder already on this computer")
    a = ap.parse_args()
    os.chdir(ROOT)
    check_computer()
    set_up_python(a.check)
    set_up_models(a.check, a.models_from)
    if problems:
        print(f"\nNot ready: {len(problems)} thing(s) above are missing.")
        return 1
    print("\nReady. Next: docs/setup.md, step 3 (your accounts).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
