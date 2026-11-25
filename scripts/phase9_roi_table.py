"""Phase-9 ablation ROI table collector.

Parses each rung's training log + CSV metrics under
``mini_simplefold/runs/phase9_ablations/`` and emits the equal-wall-clock
ROI table (ms/step, speed ratio vs M0, peak VRAM, steps-in-20m, val_tm at
equal-step and equal-wall marks, delta vs M0, bond, chirality) plus the
pre-registered KEEP/PRUNE verdicts.

Usage:
    python scripts/phase9_roi_table.py [--runs M0_control A_opt ...]
        [--baseline M0_control] [--markdown]
"""

from __future__ import annotations

import argparse
import csv
import re
import statistics
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "mini_simplefold" / "runs" / "phase9_ablations"

VAL_RE = re.compile(
    r"\[VAL\] step (\d+) \(active ([\d.]+)s"
    r"(?: stepmark=(\d+)| wallmark=(\d+)min)?\): (.*)$")
METRIC_RE = re.compile(r"(\w+)=([-\d.]+)")


def parse_run(name: str) -> Optional[Dict]:
    # Run dirs may drop a suffix the log keeps (M0_control.log -> M0/).
    candidates = [RUNS_DIR / name,
                  RUNS_DIR / name.replace("_control", "")]
    run_dir = next((d for d in candidates if d.exists()), None)
    log_path = RUNS_DIR / f"{name}.log"
    if run_dir is None or not log_path.exists():
        return None
    out = {"name": name, "vals": [], "ms_step": None, "peak_vram": 0.0,
           "final_step": 0}

    # -- steady-state ms/step + peak VRAM from train_metrics.csv --------
    csv_path = run_dir / "train_metrics.csv"
    if csv_path.exists():
        rows = list(csv.DictReader(open(csv_path)))
        if rows:
            steady = [float(r["ms_per_step"]) for r in rows[100:]
                      if r.get("ms_per_step")]
            if steady:
                out["ms_step"] = statistics.median(steady[-200:])
            out["peak_vram"] = max(
                (float(r["peak_vram_gb"]) for r in rows
                 if r.get("peak_vram_gb")), default=0.0)
            out["final_step"] = int(rows[-1]["step"])

    # -- validation marks from the log -----------------------------------
    for line in log_path.read_text().splitlines():
        m = VAL_RE.search(line)
        if not m:
            continue
        step, active, stepmark, wallmark = m.group(1), m.group(2), \
            m.group(3), m.group(4)
        metrics = dict(METRIC_RE.findall(m.group(5)))
        out["vals"].append({
            "step": int(step), "active_s": float(active),
            "tag": (f"step{stepmark}" if stepmark
                    else (f"wall{wallmark}m" if wallmark else "interval")),
            "val_tm": float(metrics.get("val_tm", "nan")),
            "val_bond": float(metrics.get("val_bond_len_err", "nan")),
            "val_chir": float(metrics.get("val_chirality_right_pct", "nan")),
        })
    return out


def val_at(run: Dict, tag: str) -> float:
    for v in run["vals"]:
        if v["tag"] == tag:
            return v["val_tm"]
    return float("nan")


def fmt(x: float, nd: int = 4) -> str:
    return f"{x:.{nd}f}" if x == x else "--"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="*",
                        default=["M0_control", "A_opt", "A_aug", "A_seqpair",
                                 "A_selfcond", "A_scale55m", "W1_combo",
                                 "B_esm3b", "B_apc", "B_afdb"])
    parser.add_argument("--baseline", default="M0_control")
    args = parser.parse_args()

    parsed = {}
    for name in args.runs:
        r = parse_run(name)
        if r and r["vals"]:
            parsed[name] = r
        else:
            print(f"[ROI] {name}: no completed validations yet; skipped.")

    base = parsed.get(args.baseline)
    if base is None:
        print(f"[ROI] baseline {args.baseline} missing.")
        return
    base_tm = {tag: val_at(base, tag) for tag in
               ("step5000", "step10000", "wall5m", "wall10m", "wall15m",
                "wall20m")}

    header = (f"| rung | ms/step | speed vs {args.baseline} | peak VRAM | "
              "steps@20m | tm@5k | tm@10k | tm@10m | tm@20m | "
              "d(tm@20m) | bond | chir% |")
    sep = "|---|---|---|---|---|---|---|---|---|---|---|---|"
    print(header)
    print(sep)
    for name, r in parsed.items():
        tm = {tag: val_at(r, tag) for tag in base_tm}
        speed = (base["ms_step"] / r["ms_step"]
                 if r["ms_step"] and base["ms_step"] else float("nan"))
        last = r["vals"][-1]
        d20 = tm["wall20m"] - base_tm["wall20m"]
        print(f"| {name} | {fmt(r['ms_step'], 1)} | {fmt(speed, 2)} | "
              f"{fmt(r['peak_vram'], 2)} | {last['step']} | "
              f"{fmt(tm['step5000'])} | {fmt(tm['step10000'])} | "
              f"{fmt(tm['wall10m'])} | {fmt(tm['wall20m'])} | "
              f"{fmt(d20, 4)} | "
              f"{fmt(last['val_bond'], 3)} | {fmt(last['val_chir'], 1)} |")

    # Per-rung validation detail (all marks).
    print()
    for name, r in parsed.items():
        marks = "  ".join(f"{v['tag']}@s{v['step']}={v['val_tm']:.4f}"
                          for v in r["vals"])
        print(f"[ROI] {name}: {marks}")


if __name__ == "__main__":
    main()
