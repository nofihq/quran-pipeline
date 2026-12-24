"""A warm subtitle engine for one flow run (run with the engine's .venv).

Reads one JSON request per line on stdin, {"audio": path, "out": dir}, runs the
engine's own in-process entry (engine.run, as evaluation/battery.py does) and
answers one JSON line: {"ok": true} or {"error": "..."}. {"lettering": [pictures]} asks
the caption judge (captions.py) instead, in the same warm process. The models stay loaded
between posts: a post takes about 1 s instead of 6-7 s of start-up.

Time limits are kept by the caller (engine_call.py), which kills this process
when a job runs too long and starts a new one for the next post. It exits when
stdin closes.
"""
from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v2"))
sys.path.append(str(Path(__file__).resolve().parent))
import engine as E  # noqa: E402


def main() -> None:
    out = sys.stdout
    sys.stdout = sys.stderr          # the engine's own prints must not mix with the answers
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            req = json.loads(line)
            if "lettering" in req:
                import captions
                answer = {"scores": captions.score(req["lettering"])}
            else:
                E.run(Path(req["audio"]), Path(req["out"]))
                answer = {"ok": True}
        except Exception as e:  # noqa: BLE001 - reported to the caller, which retries the post later
            traceback.print_exc()
            answer = {"error": f"{type(e).__name__}: {e}"[:400]}
        out.write(json.dumps(answer) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
