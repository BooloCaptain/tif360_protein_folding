#!/usr/bin/env bash
# Watches the REAL Windows C: free space (via the /mnt/c drvfs mount, which
# reports the true Windows value — unlike `df /` inside WSL, which shows the
# virtual vhdx size).
#
# Logs to logs/disk_watch.log every INTERVAL seconds.
# - Warns when C: free space drops below WARN_GB.
# - Stops the training process when C: free space drops below KILL_GB,
#   to prevent the WSL vhdx from filling the Windows disk.
#
# Usage: bash scripts/watch_disk.sh
set -uo pipefail

WARN_GB=10
KILL_GB=3
INTERVAL=300
LOG_DIR="logs"
LOG_FILE="${LOG_DIR}/disk_watch.log"

mkdir -p "${LOG_DIR}"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Disk watcher started (warn<${WARN_GB}GB, kill<${KILL_GB}GB, every ${INTERVAL}s)" >> "${LOG_FILE}"

while true; do
    AVAIL_KB=$(df -k /mnt/c 2>/dev/null | awk 'NR==2 {print $4}')
    if [ -z "${AVAIL_KB}" ]; then
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] ERROR: could not read /mnt/c free space" >> "${LOG_FILE}"
        sleep "${INTERVAL}"
        continue
    fi
    AVAIL_GB=$(( AVAIL_KB / 1024 / 1024 ))
    TS=$(date '+%Y-%m-%d %H:%M:%S')

    if [ "${AVAIL_GB}" -le "${KILL_GB}" ]; then
        echo "[${TS}] CRITICAL: only ${AVAIL_GB} GB free on C: — stopping training to avoid filling the disk." >> "${LOG_FILE}"
        if pkill -f "src.train_confidence_model"; then
            echo "[${TS}] Training process stopped by disk watcher." >> "${LOG_FILE}"
        fi
    elif [ "${AVAIL_GB}" -le "${WARN_GB}" ]; then
        echo "[${TS}] WARNING: C: free space is low (${AVAIL_GB} GB)." >> "${LOG_FILE}"
    else
        echo "[${TS}] OK: C: free ${AVAIL_GB} GB" >> "${LOG_FILE}"
    fi
    sleep "${INTERVAL}"
done
