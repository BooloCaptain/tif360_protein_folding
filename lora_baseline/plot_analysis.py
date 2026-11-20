"""Post-training analysis plots for the LoRA-ESM2 baseline.

Reads the training/validation CSVs and the evaluation summaries and produces:

  1. training_curves.png   -- NLL / distogram / 3D / LR vs step
  2. generalization.png    -- train vs validation total loss, best checkpoint
  3. tokens_per_step.png   -- batching steady-state check (sawtooth regression)
  4. eval_comparison.png   -- legacy vs new (984 convention) vs new (true test)
  5. bucket_tm.png         -- length-stratified TM-Score, base vs refined

Usage:
    python -m lora_baseline.plot_analysis [--output-dir lora_baseline/outputs/analysis]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Legacy report numbers (README "Results at a glance", N=984 train-derived
# stratified subset, base -> L-BFGS refined).
LEGACY_984 = {
    "Global": {"tm": (0.18, 0.31), "gdt": (0.12, 0.22), "rmsd": (18.6, 12.8)},
    "Short":  {"tm": (0.20, 0.33), "gdt": (0.18, 0.29), "rmsd": (12.3, 9.3)},
    "Medium": {"tm": (0.15, 0.30), "gdt": (0.03, 0.11), "rmsd": (25.5, 16.3)},
    "Long":   {"tm": (0.08, 0.16), "gdt": (0.00, 0.01), "rmsd": (50.9, 33.3)},
}

LAMBDA_GEOM, LAMBDA_DISTO, LAMBDA_3D = 0.1, 0.2, 1.0


def _read_csv(path):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def _rolling(x, k=10):
    x = np.asarray(x, dtype=float)
    if len(x) < k:
        return x
    kernel = np.ones(k) / k
    return np.convolve(x, kernel, mode="valid")


def plot_training_curves(train, out_dir):
    step = np.array([int(r["step"]) for r in train])
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    panels = [
        ("nll", "Gaussian NLL (incl. compass)", axes[0, 0]),
        ("disto", "Distogram CE", axes[0, 1]),
        ("3d_local", "Sliding-window 3D dRMSD (A)", axes[1, 0]),
        ("lr", "Learning rate", axes[1, 1]),
    ]
    for key, title, ax in panels:
        vals = np.array([float(r[key]) for r in train])
        ax.plot(step, vals, alpha=0.25, lw=0.8, color="tab:blue")
        if key != "lr":
            k = 10
            ax.plot(step[k - 1:][: len(_rolling(vals, k))], _rolling(vals, k),
                    lw=1.8, color="tab:blue", label="rolling mean (10)")
        ax.set_title(title)
        ax.set_xlabel("step")
        ax.grid(alpha=0.3)
    axes[0, 0].legend()
    fig.suptitle("LoRA-ESM2 training curves (10,000 steps)")
    fig.tight_layout()
    path = os.path.join(out_dir, "training_curves.png")
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def plot_generalization(train, valid, out_dir):
    tstep = np.array([int(r["step"]) for r in train])
    ttotal = (LAMBDA_GEOM * np.array([float(r["nll"]) for r in train])
              + LAMBDA_DISTO * np.array([float(r["disto"]) for r in train])
              + LAMBDA_3D * np.array([float(r["3d_local"]) for r in train]))
    vstep = np.array([int(r["step"]) for r in valid])
    vtotal = np.array([float(r["val_total"]) for r in valid])
    best_total = np.array([float(r["best_total"]) for r in valid])
    best_step = int(vstep[int(np.argmin(best_total))])

    fig, ax = plt.subplots(figsize=(10, 6))
    k = 10
    ax.plot(tstep[k - 1:][: len(_rolling(ttotal, k))], _rolling(ttotal, k),
            color="tab:blue", label="train total (rolling)")
    ax.plot(vstep, vtotal, "o-", ms=3, lw=1.2, color="tab:orange",
            label="validation total (155 held-out proteins)")
    ax.axvline(best_step, color="tab:red", ls="--",
               label=f"best checkpoint (step {best_step}, val_total {best_total.min():.3f})")
    ax.axvspan(best_step, vstep[-1], color="tab:red", alpha=0.06,
               label="post-best (mild overfitting)")
    ax.set_xlabel("step")
    ax.set_ylabel("weighted total loss")
    ax.set_title("Generalization: train vs validation")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = os.path.join(out_dir, "generalization.png")
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path, best_step


def plot_tokens_per_step(train, out_dir):
    step = np.array([int(r["step"]) for r in train])
    tokens = np.array([int(r["tokens"]) for r in train])
    per_step = np.diff(tokens) / np.diff(step)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(step[1:], per_step, lw=1.0, color="tab:blue")
    ax.axhline(np.median(per_step), color="tab:green", ls="--",
               label=f"median {np.median(per_step) / 1e3:.1f}k tokens/step")
    ax.set_xlabel("step")
    ax.set_ylabel("tokens / step")
    ax.set_title("Batching steady state (sawtooth regression check)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = os.path.join(out_dir, "tokens_per_step.png")
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def _bars(ax, groups, series, title, ylabel, fmt="{:.2f}"):
    """groups: list of labels; series: dict name -> list of (base, refined)."""
    width = 0.8 / len(series)
    x = np.arange(len(groups))
    for i, (name, values, color) in enumerate(series):
        base = [v[0] for v in values]
        ref = [v[1] for v in values]
        ax.bar(x + (i - len(series) / 2 + 0.5) * width - width / 4, base,
               width / 2, color=color, alpha=0.45, label=f"{name} (base)")
        ax.bar(x + (i - len(series) / 2 + 0.5) * width + width / 4, ref,
               width / 2, color=color, label=f"{name} (refined)")
        for xi, (b, r) in zip(x + (i - len(series) / 2 + 0.5) * width, values):
            ax.annotate(fmt.format(r), (xi + width / 4, r),
                        ha="center", va="bottom", fontsize=7, rotation=45)
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3, axis="y")


def plot_eval_comparison(new984, test39, out_dir):
    groups = ["Legacy 984*\n(train-derived)", "LoRA-ESM2 984*\n(train-derived)",
              "LoRA-ESM2 test\n(TRUE held-out)"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for key, title, ylabel in [
        ("tm", "TM-Score (higher better)", "TM-Score"),
        ("gdt", "GDT-TS (higher better)", "GDT-TS"),
        ("rmsd", "RMSD after Kabsch, A (lower better)", "RMSD (A)"),
    ]:
        if key == "rmsd":
            base_k, ref_k = "base_rmsd", "refined_rmsd"
            legacy_vals = LEGACY_984["Global"]["rmsd"]
            fmt = "{:.1f}"
        elif key == "gdt":
            base_k, ref_k = "base_gdt_ts", "refined_gdt_ts"
            legacy_vals = LEGACY_984["Global"]["gdt"]
            fmt = "{:.2f}"
        else:
            base_k, ref_k = "base_tm_score", "refined_tm_score"
            legacy_vals = LEGACY_984["Global"]["tm"]
            fmt = "{:.2f}"
        series = [
            ("legacy", [legacy_vals], "tab:gray"),
            ("new-984", [(new984["Global"][base_k], new984["Global"][ref_k])], "tab:blue"),
            ("test-39", [(test39["Global"][base_k], test39["Global"][ref_k])], "tab:green"),
        ]
        _bars(axes[["tm", "gdt", "rmsd"].index(key)], groups, series, title, ylabel, fmt=fmt)
    axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Benchmark comparison: * = the legacy 'N=984' convention "
                 "(stratified subset of train-eval, NOT held-out)")
    fig.tight_layout()
    path = os.path.join(out_dir, "eval_comparison.png")
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def plot_bucket_tm(new984, test39, out_dir):
    buckets = ["Short (<200)", "Medium (200-499)", "Long (>=500)"]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    series = [
        ("legacy 984*", [LEGACY_984[b]["tm"] for b in ("Short", "Medium", "Long")], "tab:gray"),
        ("LoRA-ESM2 984*", [(new984[b]["base_tm_score"], new984[b]["refined_tm_score"])
                            for b in ("Short", "Medium", "Long")], "tab:blue"),
        ("LoRA-ESM2 test", [(test39[b]["base_tm_score"], test39[b]["refined_tm_score"])
                            for b in ("Short", "Medium", "Long")], "tab:green"),
    ]
    _bars(ax, buckets, series, "TM-Score by length bucket (base vs L-BFGS refined)",
          "TM-Score")
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = os.path.join(out_dir, "bucket_tm.png")
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def main(argv: Optional[list] = None) -> None:
    parser = argparse.ArgumentParser(description="Post-training analysis plots")
    parser.add_argument("--output-dir", default="lora_baseline/outputs/analysis")
    args = parser.parse_args(argv)
    out_dir = args.output_dir
    os.makedirs(out_dir, exist_ok=True)

    train = _read_csv("lora_baseline/outputs/training_metrics.csv")
    valid = _read_csv("lora_baseline/outputs/validation_metrics.csv")
    with open("lora_baseline/eval_results/summary.json") as fh:
        new984 = json.load(fh)
    with open("lora_baseline/eval_results/summary_test_split.json") as fh:
        test39 = json.load(fh)

    p1 = plot_training_curves(train, out_dir)
    p2, best_step = plot_generalization(train, valid, out_dir)
    p3 = plot_tokens_per_step(train, out_dir)
    p4 = plot_eval_comparison(new984, test39, out_dir)
    p5 = plot_bucket_tm(new984, test39, out_dir)

    # Text summary for the console.
    vtotal = np.array([float(r["val_total"]) for r in valid])
    vstep = np.array([int(r["step"]) for r in valid])
    tokens = np.array([int(r["tokens"]) for r in train])
    per_step = np.diff(tokens) / np.diff(np.array([int(r["step"]) for r in train]))
    print(f"[ANALYSIS] Best checkpoint: step {best_step} "
          f"(val_total {vtotal.min():.4f}); final val_total "
          f"{vtotal[-1]:.4f} (overfit gap {vtotal[-1] - vtotal.min():+.4f})")
    print(f"[ANALYSIS] Median throughput: {np.median(per_step) / 1e3:.1f}k tokens/step "
          f"(min {per_step.min() / 1e3:.1f}k, max {per_step.max() / 1e3:.1f}k)")
    for p in (p1, p2, p3, p4, p5):
        print(f"[ANALYSIS] Wrote {p}")


if __name__ == "__main__":
    main()
