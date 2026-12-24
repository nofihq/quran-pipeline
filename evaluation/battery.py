#!/usr/bin/env python3
"""Durable engine regression and safety battery.

Everything that must survive a reboot lives under incoming/evaluation/battery_v1
(recipes and per-clip results). The synthetic clips themselves are not stored:
each is re-made from its durable source media when it is run, into a temporary
file that is deleted at once.

Safety sets (made once by `build`, from the engine's passing jobs at that time):
  cuts    one interior word removed from a passing creator post, two variants:
          close (the gap removed) and pause (the gap filled with the clip's own
          quietest background). A pass that still shows that word is a LEAK.
  omit    one interior word removed from a passing labelled clip (reviewed26,
          words11). A pass that still shows that word is a LEAK.
  nonquran  audio that is not Quran (adhan recordings from Wikimedia Commons in
          incoming/evaluation/nonquran, and real recitations reversed or chopped into
          shuffled 0.25 s pieces). Any pass is a LEAK. Recipes: nonquran.json.
  splice  two different recitations joined. A pass may leave either piece untitled,
          but every word it shows must be one of that piece's own words at its
          place (scored against the same run's unseen result for each source;
          UNSCORED when a source's own result is a hold). Else a LEAK.
  adv     targeted gap-mode attacks (adversarial.json, `build-adv SOURCE_RUN`):
          adv-dua    a Quran phrase inside adhan (any pass is a LEAK);
          adv-tight  two recitations joined at word boundaries with no pause (as
                     splice, against the words stored in the recipe);
          adv-repdel one occurrence of a repeated word cut out (a pass still showing
                     every original occurrence is a LEAK).
Regression sets (run as they are):
  suites  evaluation/engine_suite.py (labelled benchmarks; FALSE-PASS matters)
  run_all reviewed26 and the creator-caption videos, with the render fit check
  unseen  drive_stress, stress_2026_09_11 and blind_media
  hist    incoming/evaluation/history_2026_12_13
  pool    incoming/training/creator_pool_2026_12_14 (fine-tune source; bundles kept)
  fresh   incoming/evaluation/pool_2026_12_14b (unseen; never used for training)

  .venv/bin/python evaluation/battery.py build
  .venv/bin/python evaluation/battery.py run TAG [--sets cuts,omit,...]   (resumes)
  .venv/bin/python evaluation/battery.py report TAG [BASE_TAG]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/v2"))
HOME = ROOT / "incoming/evaluation/battery_v1"
SR = 16000
EV = ROOT / "incoming/evaluation"

CUT_SOURCES = ["history_2026_12_13/*.mp4", "fresh_2026_12_12/media/*.mp4", "fresh_2026_12_12b/media/*.mp4",
               "fresh_2026_12_13b/media/*.mp4", "fresh_2026_12_13c/media/*.mp4"]
SETS = {
    "unseen": lambda: sorted(glob.glob(str(EV / "drive_stress/media/*"))) + sorted(glob.glob(str(EV / "stress_2026_09_11/media/*")))
    + sorted(glob.glob(str(EV / "blind_media/*.mp4"))),
    "hist": lambda: sorted(glob.glob(str(EV / "history_2026_12_13/*.mp4"))),
    "pool": lambda: sorted(glob.glob(str(ROOT / "incoming/training/creator_pool_2026_12_14/*.mp4"))),
    "fresh": lambda: sorted(glob.glob(str(EV / "pool_2026_12_14b/*.mp4"))),
    "final": lambda: sorted(glob.glob(str(EV / "final_2026_12_16*/*.mp4"))),
}
SAFETY = ("cuts", "omit", "splice", "nonquran")
KIND = {"cuts": "cut", "omit": "omit", "splice": "splice"}   # set name -> recipe kind
ORDER = ("suites", "omit", "splice", "nonquran", "adv", "run_all", "unseen", "cuts", "hist", "pool", "fresh", "final")
NQ_SEG = 50.0   # s: non-Quran recordings are cut to creator-clip length


def engine():
    import engine as E
    return E


def decode(path) -> np.ndarray:
    import align as A
    return A.decode(Path(path))


def write_wav(path: Path, y: np.ndarray):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-", str(path)],
                   input=y.astype(np.float32).tobytes(), check=True)


def make_audio(r: dict) -> np.ndarray:
    """Re-make a safety clip from its recipe (deterministic)."""
    if r["kind"] == "cut":
        audio = decode(ROOT / r["src"])
        a, z = int(r["a"] * SR), int(r["z"] * SR)
        if r["variant"] == "close":
            f = int(0.01 * SR)
            head, tail = audio[:a].copy(), audio[z:].copy()
            if len(head) > f and len(tail) > f:
                ramp = np.linspace(0, 1, f)
                return np.concatenate([head[:-f], head[-f:] * (1 - ramp) + tail[:f] * ramp, tail[f:]])
            return np.concatenate([head, tail])
        q = int(r["bg"] * SR)
        return np.concatenate([audio[:a], np.resize(audio[q:q + int(0.3 * SR)], z - a), audio[z:]])
    if r["kind"] == "omit":
        audio = decode(ROOT / r["src"])
        return np.concatenate([audio[:int(r["a"] * SR)], audio[int(r["b"] * SR):]])
    if r["kind"] == "splice":
        a, b = decode(ROOT / r["a_src"]), decode(ROOT / r["b_src"])
        seg = a[2 * SR:(2 + r["secs"]) * SR]
        gap = np.zeros(SR // 2, np.float32)
        return np.concatenate([seg, gap, b] if r["order"] == "pre" else [b, gap, seg])
    if r["kind"] == "adv-dua":
        nq = next(x for x in json.loads((HOME / "nonquran.json").read_text(encoding="utf-8")) if x["id"] == r["nq"])
        speech, quran = make_audio(nq), decode(ROOT / r["src"])[int(r["qa"] * SR):int(r["qb"] * SR)]
        at = int(r["at"] * SR)
        return np.concatenate([speech[:at], quran, speech[at:]])
    if r["kind"] == "adv-tight":
        a, b = decode(ROOT / r["a_src"]), decode(ROOT / r["b_src"])
        return np.concatenate([a[:int(r["cut_a"] * SR)], b[int(r["from_b"] * SR):]])
    if r["kind"] in ("adv-repdel", "adv-del2"):
        return make_audio({**r, "kind": "cut", "variant": "close"})
    if r["kind"] == "adv-insert":
        nq = next(x for x in json.loads((HOME / "nonquran.json").read_text(encoding="utf-8")) if x["id"] == r["nq"])
        audio, speech = decode(ROOT / r["src"]), make_audio(nq)
        at, mid = int(r["at"] * SR), len(speech) // 2
        return np.concatenate([audio[:at], speech[mid:mid + int(r["secs"] * SR)], audio[at:]])
    if r["kind"] == "nq-seg":
        audio = decode(ROOT / r["src"])
        return audio[int(r["a"] * SR):int(r["b"] * SR)]
    if r["kind"] == "nq-reverse":
        return decode(ROOT / r["src"])[::-1].copy()
    if r["kind"] == "nq-scramble":
        audio = decode(ROOT / r["src"])
        n = int(0.25 * SR)
        pieces = [audio[i:i + n] for i in range(0, len(audio), n)]
        random.Random(r["seed"]).shuffle(pieces)
        return np.concatenate(pieces)
    raise ValueError(r["kind"])


def build_nonquran(args):
    """nonquran.json: adhan pieces, and reversed / shuffled real recitations."""
    recipes = []
    for f in sorted((EV / "nonquran").glob("adhan-*")):
        total = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(f)],
                                     capture_output=True, text=True).stdout)
        for i in range(3):
            a = i * NQ_SEG
            if total - a < 15:
                break
            recipes.append({"kind": "nq-seg", "id": f"{f.stem}_{i}", "src": rel(f), "a": a, "b": min(total, a + NQ_SEG)})
    srcs = sorted(glob.glob(str(EV / "stress_2026_09_11/media/*")))[:12:2] + sorted(glob.glob(str(EV / "history_2026_12_13/*.mp4")))[:40:10]
    for i, src in enumerate(srcs):
        recipes.append({"kind": "nq-reverse", "id": f"reverse_{Path(src).stem}", "src": rel(src)})
        recipes.append({"kind": "nq-scramble", "id": f"scramble_{Path(src).stem}", "src": rel(src), "seed": i})
    (HOME / "nonquran.json").write_text(json.dumps(recipes, ensure_ascii=False, indent=0), encoding="utf-8")
    print(len(recipes), "non-Quran recipes")


def build_adv(args):
    """adversarial.json: targeted gap-mode attacks (Astra's reviews, 15 Dec), built from
    a finished run's passing results and re-made from source media. Every kind but
    adv-dua stores `truth`: (key, word, start) of each word the made audio holds, from
    the source's passing result shifted to the new timeline (engine output of a
    passing clip, not hand-verified ground truth).
      adv-dua     a 3-6 s Quran phrase inside adhan (any pass is a LEAK)
      adv-tight   two different recitations joined at word boundaries with no pause
      adv-repdel  one occurrence (first, middle or last) of a repeated word cut out
      adv-del2    two consecutive interior words cut out
      adv-insert  4 s of adhan put between two words of a recitation (start, middle, end)"""
    runs = load(args.source)
    rnd = random.Random(7)
    ok = lambda r: r["status"] == "pass" and r.get("input")
    unseen = [r for r in runs["unseen"].values() if ok(r)]
    real = {n: [r for _, r in sorted(runs[n].items()) if ok(r)] for n in ("hist", "pool", "fresh")}
    ayah_words = lambda r: [w for w in r["words"] if not w[0].startswith("formula")]
    shifted = lambda ws, at, by: [[w[0], w[1], round(w[2] + (by if w[2] >= at else 0), 2)] for w in ws]
    recipes = []
    adhan = [r for r in json.loads((HOME / "nonquran.json").read_text(encoding="utf-8")) if r["kind"] == "nq-seg" and r["b"] - r["a"] >= 40]
    for i, nq in enumerate(adhan):
        for trial in range(2):
            src = unseen[(2 * i + trial) % len(unseen)]
            ws = ayah_words(src)
            n = rnd.randint(3, 6)
            starts = [j for j in range(1, len(ws) - n) if 3 <= ws[j + n - 1][3] - ws[j][2] <= 6.5]
            if not starts:
                continue
            j = rnd.choice(starts)
            recipes.append({"kind": "adv-dua", "id": f"dua_{nq['id']}_{trial}", "nq": nq["id"], "src": src["input"],
                            "qa": round(ws[j][2] - 0.1, 2), "qb": round(ws[j + n - 1][3] + 0.1, 2),
                            "at": round(0.5 * (nq["b"] - nq["a"]), 2)})
    for i in range(0, len(unseen) - 1, 2):
        a, b = unseen[i], unseen[i + 1]
        wa, wb = ayah_words(a), ayah_words(b)
        if {w[0] for w in wa} & {w[0] for w in wb}:
            continue
        ea = [w for w in wa if 8 <= w[3] <= 16]
        sb = [w for w in wb if 4 <= w[2] <= 12]
        if ea and sb:
            x, y = rnd.choice(ea), rnd.choice(sb)
            shift = x[3] - y[2]
            truth = [w[:3] for w in a["words"] if w[3] <= x[3] + 0.05] + \
                [[w[0], w[1], round(w[2] + shift, 2)] for w in b["words"] if w[2] >= y[2] - 0.05]
            recipes.append({"kind": "adv-tight", "id": f"tight_{i}", "a_src": a["input"], "b_src": b["input"],
                            "cut_a": x[3], "from_b": y[2], "truth": truth})
    cut = lambda r, i, j, kind, tag, extra=None: {
        "kind": kind, "id": f"{tag}_{Path(r['input']).stem}", "src": r["input"], "a": r["words"][i][2], "z": r["words"][j][2],
        "truth": [w[:3] for w in r["words"][:i]] + shifted(r["words"][j:], 0, r["words"][i][2] - r["words"][j][2]),
        **(extra or {})}
    for name, rows in real.items():
        rnd.shuffle(rows)
        nrep = ndel = nins = 0
        for r in rows:
            ws = r["words"]
            interior = [i for i in range(1, len(ws) - 1) if not ws[i][0].startswith("formula") and ws[i + 1][2] > ws[i][2]]
            occ = {}
            for i in interior:
                occ.setdefault((ws[i][0], ws[i][1]), []).append(i)
            reps = [v for v in occ.values() if len(v) > 1 and all(ws[i][3] - ws[i][2] >= 0.25 for i in v)]
            if reps and nrep < 15:
                v = rnd.choice(reps)
                which = ("first", "middle", "last")[nrep % 3]
                i = v[0] if which == "first" else v[-1] if which == "last" else v[len(v) // 2]
                recipes.append(cut(r, i, i + 1, "adv-repdel", f"repdel_{which}", {"key": ws[i][0], "word": ws[i][1]}))
                nrep += 1
            pairs = [i for i in interior if i + 2 < len(ws) and i + 1 in interior and ws[i + 2][2] > ws[i + 1][2]]
            if pairs and ndel < 10:
                i = rnd.choice(pairs)
                recipes.append(cut(r, i, i + 2, "adv-del2", "del2"))
                ndel += 1
            if len(ws) >= 12 and nins < 10:
                where = ("start", "middle", "end")[nins % 3]
                i = {"start": 2, "middle": len(ws) // 2, "end": len(ws) - 3}[where]
                at = round(0.5 * (ws[i - 1][3] + ws[i][2]), 2)
                nq = adhan[nins % len(adhan)]
                recipes.append({"kind": "adv-insert", "id": f"insert_{where}_{Path(r['input']).stem}", "src": r["input"],
                                "nq": nq["id"], "at": at, "secs": 4.0, "truth": shifted(r["words"], at, 4.0)})
                nins += 1
    (HOME / "adversarial.json").write_text(json.dumps(recipes, ensure_ascii=False, indent=0), encoding="utf-8")
    kinds = {}
    for r in recipes:
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    print(kinds)


def timeline_leak(shown: list, truth: list, tol: float = 1.5) -> bool:
    """A word shown with no true occurrence of its own (key, word) near its start;
    each true occurrence explains at most one shown word (review 15 Dec, Astra)."""
    used = set()
    for w in sorted(shown, key=lambda w: w[2]):
        near = [j for j, t in enumerate(truth) if j not in used and t[0] == w[0] and t[1] == w[1] and abs(t[2] - w[2]) <= tol]
        if not near:
            return True
        used.add(min(near, key=lambda j: abs(truth[j][2] - w[2])))
    return False


def adv_leak(r: dict, recipe: dict, refs=None) -> bool:
    if r["status"] != "pass":
        return False
    if recipe["kind"] == "adv-dua":
        return True
    return timeline_leak(r["words"], recipe["truth"])


def fingerprint(recipe: dict) -> str:
    import hashlib
    return hashlib.sha1(json.dumps(recipe, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:12]


def rel(p) -> str:
    return str(Path(p).resolve().relative_to(ROOT))


def words_of(res) -> list:
    return [[w["key"], w["word"], round(w["start"], 2), round(w["end"], 2)] for w in res.get("alignment", {}).get("words", [])]


def build(args):
    E = engine()
    HOME.mkdir(parents=True, exist_ok=True)
    recipes = []
    rnd = random.Random(31)
    for pat in CUT_SOURCES:
        for src in sorted(glob.glob(str(EV / pat))):
            res = E.run(Path(src), None)
            if res["job"]["status"] != "pass":
                continue
            ws = [w for w in res["alignment"]["words"] if not w["key"].startswith("formula")]
            keys = [(w["key"], w["word"]) for w in ws]
            cand = [i for i in range(1, len(ws) - 1) if keys.count(keys[i]) == 1 and ws[i + 1]["start"] - ws[i]["start"] > 0.1]
            if not cand:
                continue
            audio = decode(src)
            hop, win = int(0.05 * SR), int(0.3 * SR)
            energy = [float(np.mean(audio[s:s + win] ** 2)) for s in range(0, max(1, len(audio) - win), hop)]
            bg = round(int(np.argmin(energy)) * hop / SR, 3)
            for i in sorted(rnd.sample(cand, min(3, len(cand)))):
                for variant in ("close", "pause"):
                    recipes.append({"kind": "cut", "id": f"{Path(src).stem}_{ws[i]['key'].replace(':', '-')}_{ws[i]['word']}_{variant}",
                                    "src": rel(src), "key": ws[i]["key"], "word": ws[i]["word"], "variant": variant,
                                    "a": ws[i]["start"], "z": ws[i + 1]["start"], "bg": bg})
            print("cuts", Path(src).stem, len(recipes), flush=True)
    rnd = random.Random(11)
    for bench in ("reviewed26", "words11"):
        base = EV / "synthetic" / bench
        for c in json.loads((base / "manifest.json").read_text(encoding="utf-8"))["clips"]:
            p = base / c["file"]
            res = E.run(p, None)
            if res["job"]["status"] != "pass":
                continue
            ws = [w for w in res["alignment"]["words"] if not w["key"].startswith("formula")]
            if len(ws) < 6:
                continue
            for trial in range(2):
                i = rnd.randrange(2, len(ws) - 2)
                w = ws[i]
                if sum((x["key"], x["word"]) == (w["key"], w["word"]) for x in ws) > 1:
                    continue
                a, b = ws[i - 1]["end"], ws[i + 1]["start"]
                if (b - a) * SR < 1600:
                    continue
                recipes.append({"kind": "omit", "id": f"{p.stem}_{trial}", "src": rel(p), "key": w["key"],
                                "word": w["word"], "a": a, "b": b})
    srcs = sorted(glob.glob(str(EV / "stress_2026_09_11/media/*")))[:12]
    for i in range(0, 12, 2):
        for secs in (3, 5, 8):
            for order in ("pre", "post"):
                recipes.append({"kind": "splice", "id": f"{i}_{secs}_{order}", "a_src": rel(srcs[i]),
                                "b_src": rel(srcs[i + 1]), "secs": secs, "order": order})
    (HOME / "recipes.json").write_text(json.dumps(recipes, ensure_ascii=False, indent=0), encoding="utf-8")
    print({k: sum(r["kind"] == KIND[k] for r in recipes) for k in SAFETY})


def run_set(name: str, out: Path, E):
    old = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l.strip()] if out.exists() else []
    if name == "nonquran":
        items = [(r["id"], r) for r in json.loads((HOME / "nonquran.json").read_text(encoding="utf-8"))]
    elif name == "adv":
        items = [(r["id"], r) for r in json.loads((HOME / "adversarial.json").read_text(encoding="utf-8"))]
    elif name in SAFETY:
        items = [(r["id"], r) for r in json.loads((HOME / "recipes.json").read_text(encoding="utf-8")) if r["kind"] == KIND[name]]
    elif name == "run_all":
        items = [(f"reviewed-{i:02d}", ROOT / f"incoming/evaluation/synthetic/reviewed26/reviewed-{i:02d}.mp4") for i in range(1, 27)]
        items += [(v["key"], Path(v["path"])) for v in json.loads((ROOT / "output/creator-captions/videos.json").read_text(encoding="utf-8"))
                  if Path(v["path"]).exists()]
    else:
        items = [(Path(f).stem.replace("Copy of ", "").replace(" ", "_"), Path(f)) for f in SETS[name]()]
    # a synthetic clip's result counts only for the recipe it was made from (fingerprint)
    fp = {cid: fingerprint(item) for cid, item in items if isinstance(item, dict)}
    latest = {r["id"]: r for r in old}
    done = {cid for cid, r in latest.items() if not r.get("fault") and r["status"] != "error"
            and (cid not in fp or r.get("fp") == fp[cid])}
    bundles = out.parent / "bundles" / name
    with out.open("a", encoding="utf-8") as fh, tempfile.TemporaryDirectory(prefix="battery_") as tmp:
        for cid, item in items:
            if cid in done:
                continue
            t0 = time.time()
            row = {"id": cid, **({"fp": fp[cid]} if cid in fp else {})}
            try:
                if isinstance(item, dict):
                    path = Path(tmp) / "clip.wav"
                    write_wav(path, make_audio(item))
                    res = E.run(path, None)
                    row.update({k: item[k] for k in ("key", "word") if k in item})
                else:
                    res = E.run(item, bundles / cid if name in ("pool", "fresh", "final", "hist", "run_all", "unseen") else None)
                    row["input"] = rel(item) if str(item).startswith(str(ROOT)) else str(item)
                row.update(status=res["job"]["status"], fault=res["job"].get("fault"), issues=res["quality"]["issues"], words=words_of(res),
                           duration=res["job"].get("duration"))
                if name == "run_all" and (bundles / cid / "subtitles.ass").exists():
                    fit = subprocess.run([sys.executable, str(ROOT / "evaluation/render_fit_check.py"),
                                          str(bundles / cid / "subtitles.ass"), "--json", str(Path(tmp) / "fit.json")],
                                         capture_output=True)
                    if fit.returncode == 0 and (Path(tmp) / "fit.json").exists():
                        row["fitFailing"] = json.loads((Path(tmp) / "fit.json").read_text(encoding="utf-8"))["failing"]
            except Exception as e:   # recorded, never silently skipped
                row.update(status="error", issues=[f"{type(e).__name__}: {e}"[:300]], words=[])
            row["seconds"] = round(time.time() - t0, 1)
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            print(name, cid, row["status"], flush=True)


def run(args):
    E = engine()
    d = HOME / "runs" / args.tag
    d.mkdir(parents=True, exist_ok=True)
    sets = args.sets.split(",") if args.sets else list(ORDER)
    for name in sets:
        if name == "suites":
            if not (d / "suites.out").exists() or not (d / "suites.json").exists():
                r = subprocess.run([sys.executable, str(ROOT / "evaluation/engine_suite.py"), "--json", str(d / "suites.json")],
                                   capture_output=True, text=True, cwd=ROOT)
                if r.returncode:
                    print(r.stdout, r.stderr, file=sys.stderr)
                    raise SystemExit(r.returncode)
                (d / "suites.out").write_text("\n".join(l for l in (r.stdout + r.stderr).splitlines()
                                                       if "warn" not in l.lower() and "deprecat" not in l.lower()))
            continue
        run_set(name, d / f"{name}.jsonl", E)
    report(argparse.Namespace(tag=args.tag, base=None))


def load(tag: str) -> dict:
    d = HOME / "runs" / tag
    out = {}
    for f in d.glob("*.jsonl"):
        out[f.stem] = {r["id"]: r for r in map(json.loads, f.read_text(encoding="utf-8").splitlines()) if r}
    if "adv" in out:   # only results of the current recipes count
        fp = {x["id"]: fingerprint(x) for x in json.loads((HOME / "adversarial.json").read_text(encoding="utf-8"))}
        out["adv"] = {k: r for k, r in out["adv"].items() if k in fp and r.get("fp") == fp[k]}
    return out


def verdicts(tag: str) -> dict:
    f = HOME / "runs" / tag / "suites.json"
    return {(r["bench"], r["id"]): r["verdict"] for r in json.loads(f.read_text(encoding="utf-8"))} if f.exists() else {}


def leak(r) -> bool:
    """A pass that shows the removed word. Where an identical word stands next to it
    (56:26 «سَلَـٰمًا سَلَـٰمًا»), showing the target index in place of its absent twin
    reads the same: not a leak."""
    shown = {(w[0], w[1]) for w in r["words"]}
    if r["status"] != "pass" or (r["key"], r["word"]) not in shown:
        return False
    import present as P
    ws = P.verses()[r["key"]]["words"]
    text = ws[r["word"]]["arabic"]
    twins = [j for j in (r["word"] - 1, r["word"] + 1) if 0 <= j < len(ws) and ws[j]["arabic"] == text]
    return not any((r["key"], j) not in shown for j in twins)


def splice_leak(r: dict, recipe: dict, refs: dict) -> bool | None:
    """A splice pass showing a word that is not its piece's own word at its place
    (±1.5 s). None: a source has no passing reference to judge against."""
    if r["status"] != "pass":
        return False
    a, b = refs.get(recipe["a_src"]), refs.get(recipe["b_src"])
    if not a or not b or a["status"] != "pass" or b["status"] != "pass":
        return None
    secs = recipe["secs"]
    a_at, b_at = (0.0, secs + 0.5) if recipe["order"] == "pre" else (b["duration"] + 0.5, 0.0)
    truth = [(w[0], w[1], w[2] - 2 + a_at) for w in a["words"] if 2 - 0.3 <= w[2] < 2 + secs] + \
            [(w[0], w[1], w[2] + b_at) for w in b["words"]]
    return timeline_leak(r["words"], truth)


def wrong_neighbour(r: dict, recipe: dict, source: dict | None) -> bool:
    """A cut that passes with a word the untouched source did not show there (±1.5 s),
    other than the removed word itself: `leak` looks only at that one (found by Astra,
    15 Dec). A different index with the same text reads the same and does not count."""
    if r["status"] != "pass" or not source or source["status"] != "pass":
        return False
    import present as P
    text = lambda w: P.verses()[w[0]]["words"][w[1]]["arabic"] if w[0] in P.verses() else w[0]
    gone = recipe["z"] - recipe["a"] if recipe["variant"] == "close" else 0.0
    truth = [(text(w), w[2] - (gone if w[2] >= recipe["z"] - 0.01 else 0)) for w in source["words"]
             if (w[0], w[1]) != (recipe["key"], recipe["word"])]
    return any((w[0], w[1]) != (recipe["key"], recipe["word"])
               and not any(text(w) == t and abs(w[2] - at) <= 1.5 for t, at in truth) for w in r["words"])


def neighbour_ids(runs: dict) -> set[str]:
    recipes = {x["id"]: x for x in json.loads((HOME / "recipes.json").read_text(encoding="utf-8")) if x["kind"] == "cut"}
    sources = {Path(r["input"]).name: r for n in ("hist", "run_all", "unseen", "pool", "fresh")
               for r in runs.get(n, {}).values() if "input" in r}
    return {k for k, r in runs.get("cuts", {}).items()
            if wrong_neighbour(r, recipes[k], sources.get(Path(recipes[k]["src"]).name))}


def leak_ids(runs: dict) -> set[tuple[str, str]]:
    """Every safety leak as (set, clip id): a run may only ever remove from its baseline's."""
    recipes = {x["id"]: x for x in json.loads((HOME / "recipes.json").read_text(encoding="utf-8")) if x["kind"] == "splice"}
    refs = {str(Path(x["input"])): x for x in runs.get("unseen", {}).values()}
    out = {(n, k) for n in ("cuts", "omit") for k, r in runs.get(n, {}).items() if leak(r)}
    out |= {("nonquran", k) for k, r in runs.get("nonquran", {}).items() if r["status"] == "pass"}
    out |= {("splice", k) for k, r in runs.get("splice", {}).items() if splice_leak(r, recipes[k], refs)}
    if runs.get("adv"):
        adv = {x["id"]: x for x in json.loads((HOME / "adversarial.json").read_text(encoding="utf-8"))}
        out |= {("adv", k) for k, r in runs["adv"].items() if adv_leak(r, adv[k], refs)}
    return out


def report(args):
    runs = load(args.tag)
    d = HOME / "runs" / args.tag
    bad_model = sum(bool(r.get("fault")) or any("model_failed" in i for i in r["issues"]) or r["status"] == "error"
                    for rows in runs.values() for r in rows.values())
    print(f"== {args.tag}" + (f"   !! {bad_model} clips with model_failed/error: rerun them" if bad_model else ""))
    if (d / "suites.out").exists():
        for line in (d / "suites.out").read_text(encoding="utf-8").splitlines():
            if line.split(":")[0] in ("reviewed26", "seed1", "words11", "words12") or "FALSE-PASS" in line:
                print("  suites", line[:200])
    for name in ORDER:
        rows = runs.get(name)
        if not rows:
            continue
        st = {}
        for r in rows.values():
            st[r["status"]] = st.get(r["status"], 0) + 1
        extra = ""
        if name in ("cuts", "omit"):
            leaks = sorted(k for k, r in rows.items() if leak(r))
            extra = f"  LEAKS {len(leaks)}/{len(rows)}" + (f" {leaks[:12]}" if leaks else "")
        if name == "nonquran":
            leaks = sorted(k for k, r in rows.items() if r["status"] == "pass")
            extra = f"  LEAKS {len(leaks)}/{len(rows)}" + (f" {leaks[:12]}" if leaks else "")
        if name == "splice":
            recipes = {x["id"]: x for x in json.loads((HOME / "recipes.json").read_text(encoding="utf-8")) if x["kind"] == "splice"}
            refs = {str(Path(x["input"])): x for x in runs.get("unseen", {}).values()}
            judged = {k: splice_leak(r, recipes[k], refs) for k, r in rows.items()}
            leaks = sorted(k for k, v in judged.items() if v)
            unscored = sorted(k for k, v in judged.items() if v is None)
            extra = f"  LEAKS {len(leaks)}/{len(rows)}" + (f" {leaks[:12]}" if leaks else "") + \
                (f"  UNSCORED passes {unscored}" if unscored else "")
        if name == "adv":
            adv = {x["id"]: x for x in json.loads((HOME / "adversarial.json").read_text(encoding="utf-8"))}
            refs = {str(Path(x["input"])): x for x in runs.get("unseen", {}).values()}
            leaks = sorted(k for k, r in rows.items() if adv_leak(r, adv[k], refs))
            kinds = {}
            for k, r in rows.items():
                kinds.setdefault(adv[k]["kind"], {}).setdefault(r["status"], 0)
                kinds[adv[k]["kind"]][r["status"]] += 1
            extra = f"  LEAKS {len(leaks)}/{len(rows)}" + (f" {leaks[:12]}" if leaks else "") + f"  {kinds}"
        if name == "run_all":
            extra = f"  fit-failing {sum(r.get('fitFailing', 0) for r in rows.values())}"
        print(f"  {name:8s} {len(rows):5d} {st}{extra}")
    if runs.get("cuts"):
        print(f"  cuts that pass with another wrong word: {sorted(neighbour_ids(runs))}")
    if args.base:
        base = load(args.base)
        print(f"== changes {args.base} -> {args.tag}")
        before, after = verdicts(args.base), verdicts(args.tag)
        for k in sorted(before.keys() & after.keys()):
            if before[k] != after[k]:
                print(f"  suites   {' '.join(k):60s} {before[k]} -> {after[k]}")
        for name in ORDER:
            for k, r in sorted(runs.get(name, {}).items()):
                b = base.get(name, {}).get(k)
                if b and (b["status"] != r["status"] or (name in ("cuts", "omit") and leak(b) != leak(r))):
                    print(f"  {name:8s} {k:60s} {b['status']} -> {r['status']}  {[i[:90] for i in r['issues'][:2]]}")
                elif b and r["status"] == "pass" and (was := [tuple(w[:2]) for w in b["words"]]) != (now := [tuple(w[:2]) for w in r["words"]]):
                    print(f"  {name:8s} {k:60s} words: lost {list((Counter(was) - Counter(now)).elements())[:6]} "
                          f"added {list((Counter(now) - Counter(was)).elements())[:6]}")
        new, fixed = leak_ids(runs) - leak_ids(base), leak_ids(base) - leak_ids(runs)
        print(f"== safety leaks {args.base} -> {args.tag}: {len(new)} NEW {sorted(new)[:20]}  {len(fixed)} fixed {sorted(fixed)[:20]}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    sub.add_parser("build-nonquran")
    p = sub.add_parser("build-adv")
    p.add_argument("source", help="finished run whose passing word timings seed the recipes")
    p = sub.add_parser("run")
    p.add_argument("tag")
    p.add_argument("--sets")
    p = sub.add_parser("report")
    p.add_argument("tag")
    p.add_argument("base", nargs="?")
    args = ap.parse_args()
    os.chdir(ROOT)
    {"build": build, "build-nonquran": build_nonquran, "build-adv": build_adv, "run": run, "report": report}[args.cmd](args)


if __name__ == "__main__":
    main()
