#!/usr/bin/env bash
# Phase 5: zero-retraining re-verification sweep on the final step-3000 EMA
# checkpoint (last.pt) of the pair-bias overfit run (strict is skipped --
# Phase 3 verdict accepted). K = 5 samples per protein.
#   (a) sample_steps in {50, 100, 200} at tau = 0.01
#       (isolates the 50-vs-200-step SDE effect),
#   (b) tau in {0.01, 0.05, 0.1, 0.5, 1.0} + ODE at sample_steps = 200.
# Pass gates: val_tm >= 0.85 (mean), bond <= 0.10 A, chirality >= 90%.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-/home/noaha/graphrnn_env/bin/python}
export PYTHONPATH="$(pwd)"

CFG=mini_simplefold/configs/overfit_32_pairbias.yaml
CKPT=mini_simplefold/runs/overfit_32_pairbias/last.pt

echo "=== (a) sample-step sweep at tau = 0.01 ==="
for STEPS in 50 100 200; do
    $PY -m mini_simplefold.evaluate --config "$CFG" --checkpoint "$CKPT" \
        --num-samples 5 --sampler sde --tau 0.01 --sample-steps "$STEPS" \
        2>&1 | grep -E "\[EVAL\]|    "
done

echo "=== (b) tau sweep + ODE at sample_steps = 200 ==="
$PY -m mini_simplefold.evaluate --config "$CFG" --checkpoint "$CKPT" \
    --num-samples 5 --sampler ode --sample-steps 200 2>&1 | grep -E "\[EVAL\]|    "
for TAU in 0.01 0.05 0.1 0.5 1.0; do
    $PY -m mini_simplefold.evaluate --config "$CFG" --checkpoint "$CKPT" \
        --num-samples 5 --sampler sde --tau "$TAU" --sample-steps 200 \
        2>&1 | grep -E "\[EVAL\]|    "
done
