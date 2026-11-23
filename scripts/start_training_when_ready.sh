#!/usr/bin/env bash
# Waits for the SidechainNet pickle download to complete, then starts a
# training run with all output logged to a timestamped file under logs/.
# Also runs scripts/watch_disk.sh alongside to guard the Windows C: drive.
#
# Usage: bash scripts/start_training_when_ready.sh [config_path]
set -uo pipefail

CONFIG="${1:-configs/early_branching_confidence_attn.yaml}"
PKL="sidechainnet_data/sidechainnet_casp12_30.pkl"
EXPECTED_SIZE=3603318549
MAX_WAIT_MIN=30

mkdir -p logs
echo "[INFO] Waiting for ${PKL} to reach ${EXPECTED_SIZE} bytes (max ${MAX_WAIT_MIN} min)..."

WAITED=0
while true; do
    SZ=$(stat -c%s "${PKL}" 2>/dev/null || echo 0)
    if [ "${SZ}" -eq "${EXPECTED_SIZE}" ]; then
        sleep 5  # let the writer finish and re-confirm
        SZ=$(stat -c%s "${PKL}" 2>/dev/null || echo 0)
        if [ "${SZ}" -eq "${EXPECTED_SIZE}" ]; then
            echo "[INFO] Dataset complete (${SZ} bytes)."
            break
        fi
    fi
    if [ "${WAITED}" -ge $(( MAX_WAIT_MIN * 60 )) ]; then
        echo "[ERROR] Timed out after ${MAX_WAIT_MIN} min waiting for the dataset (size now ${SZ})." >&2
        exit 1
    fi
    sleep 10
    WAITED=$(( WAITED + 10 ))
done

# Start the C: disk-space watcher in the background.
bash scripts/watch_disk.sh &
WATCHER_PID=$!
echo "[INFO] Disk watcher running (pid ${WATCHER_PID}, log: logs/disk_watch.log)."

LOG_FILE="logs/train_$(basename "${CONFIG}" .yaml)_$(date +%Y%m%d_%H%M%S).log"
echo "[INFO] Starting training: ${CONFIG}"
echo "[INFO] Output log: ${LOG_FILE}"

python -u -m src.train_confidence_model --config "${CONFIG}" 2>&1 | tee "${LOG_FILE}"
TRAIN_EXIT=$?

kill "${WATCHER_PID}" 2>/dev/null
echo "[INFO] Training exited with code ${TRAIN_EXIT}. Log saved to ${LOG_FILE}."
exit "${TRAIN_EXIT}"
