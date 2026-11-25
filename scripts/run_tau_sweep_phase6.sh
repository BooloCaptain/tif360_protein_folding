#!/usr/bin/env bash
# Phase 6: SO(3)-chiral closure sweep on the step-3000 EMA checkpoint
# (last.pt) of the compiled pair-bias overfit re-run. K = 5 samples per
# protein, S = 200; tau in {0.01, 0.05, 0.5} + ODE.
# Pass gates (3/3): tm_mean >= 0.85 (S=200, tau=0.01), bond <= 0.10 A,
# chirality R% >= 90%. Mirror diagnostics (tm_mirror_inv,
# mirror_flip_pct) are reported but never gate.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-/home/noaha/graphrnn_env/bin/python}
export PYTHONPATH="$(pwd)"

CFG=mini_simplefold/configs/overfit_32_pairbias.yaml
CKPT=mini_simplefold/runs/overfit_32_pairbias/last.pt

echo "=== Phase 6: S=200 tau sweep + ODE (K=5) ==="
$PY -m mini_simplefold.evaluate --config "$CFG" --checkpoint "$CKPT" \
    --num-samples 5 --sampler ode --sample-steps 200 2>&1 | grep -E "\[EVAL\]|    "
for TAU in 0.01 0.05 0.5; do
    $PY -m mini_simplefold.evaluate --config "$CFG" --checkpoint "$CKPT" \
        --num-samples 5 --sampler sde --tau "$TAU" --sample-steps 200 \
        2>&1 | grep -E "\[EVAL\]|    "
done
