#!/usr/bin/env python3
"""
Sequential ARCH pipeline (daemon-friendly):
  multiseed -> evasion -> poisoning -> defenses -> manuscript

Logs to results/pipeline.log and results/pipeline_status.json
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "results" / "pipeline.log"
STATUS = ROOT / "results" / "pipeline_status.json"
PY = ROOT / ".venv" / "bin" / "python"

STEPS = [
    ("multiseed_baselines", [str(PY), "experiments/run_multiseed_baselines.py", "--seeds", "5", "--bootstrap", "100"]),
    ("evasion", [str(PY), "experiments/run_evasion.py", "--n-restarts", "20", "--n-steps", "40"]),
    ("poisoning", [str(PY), "experiments/run_poisoning.py"]),
    ("defenses", [str(PY), "experiments/run_defenses.py"]),
    ("manuscript", [str(PY), "scripts/build_manuscript.py"]),
]


def log(msg: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    line = f"[{datetime.now(timezone.utc).isoformat()}] {msg}"
    print(line, flush=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


def write_status(payload: dict) -> None:
    STATUS.write_text(json.dumps(payload, indent=2) + "\n")


def main() -> int:
    # Freeze protocol marker
    protocol = ROOT / "PROTOCOL.md"
    text = protocol.read_text()
    if "Frozen draft v0.1.0" in text:
        protocol.write_text(
            text.replace(
                "Frozen draft v0.1.0",
                "Frozen v1.0.0 (attacks authorized after this freeze)",
            )
        )
        log("PROTOCOL frozen to v1.0.0")

    state = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "steps": [],
        "current": None,
        "finished": False,
        "ok": True,
    }
    write_status(state)

    for name, cmd in STEPS:
        state["current"] = name
        write_status(state)
        log(f"START {name}: {' '.join(cmd)}")
        t0 = time.time()
        proc = subprocess.run(
            cmd,
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        elapsed = time.time() - t0
        with LOG.open("a") as f:
            f.write(proc.stdout or "")
            f.write(f"\n[exit {proc.returncode}] elapsed_sec={elapsed:.1f}\n")
        step_rec = {
            "name": name,
            "returncode": proc.returncode,
            "elapsed_sec": round(elapsed, 1),
        }
        state["steps"].append(step_rec)
        write_status(state)
        if proc.returncode != 0:
            log(f"FAIL {name} rc={proc.returncode} after {elapsed:.1f}s")
            state["finished"] = True
            state["ok"] = False
            state["current"] = None
            write_status(state)
            return proc.returncode
        log(f"DONE {name} in {elapsed:.1f}s")

    state["finished"] = True
    state["ok"] = True
    state["current"] = None
    state["ended_at"] = datetime.now(timezone.utc).isoformat()
    write_status(state)
    log("PIPELINE COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
