#!/usr/bin/env bash
# Fast parallel download of the SidechainNet CASP12 30% pickle.
# Replaces sidechainnet's slow single-stream downloader (~380 KB/s).
# The server supports HTTP range requests, so we fetch N chunks in parallel
# and concatenate them into sidechainnet_data/ where scn.load() expects them.
set -euo pipefail

URL="https://bits.csb.pitt.edu/~jok120/sidechainnet_data/sidechainnet_casp12_30.pkl"
OUT_DIR="sidechainnet_data"
OUT_FILE="${OUT_DIR}/sidechainnet_casp12_30.pkl"
N_PARTS=16
PART_DIR="$(mktemp -d /tmp/scn_parts.XXXXXX)"

# Query total size via a 1-byte range request.
TOTAL=$(curl -s -r 0-0 -o /dev/null -D - "$URL" | tr -d '\r' | awk 'tolower($1) ~ /^content-range:/ {print $3}' | sed 's|.*/||')
if [ -z "${TOTAL}" ] || [ "${TOTAL}" -le 0 ]; then
    echo "[ERROR] Could not determine remote file size." >&2
    exit 1
fi
echo "[INFO] Total size: ${TOTAL} bytes, downloading in ${N_PARTS} parallel parts."

CHUNK=$(( (TOTAL + N_PARTS - 1) / N_PARTS ))

pids=()
for i in $(seq 0 $((N_PARTS - 1))); do
    START=$(( i * CHUNK ))
    END=$(( (i + 1) * CHUNK - 1 ))
    [ "${END}" -ge "${TOTAL}" ] && END=$(( TOTAL - 1 ))
    [ "${START}" -gt "${END}" ] && break
    PART="$(printf 'part_%02d' "${i}")"
    echo "[INFO] Part ${i}: bytes ${START}-${END}"
    curl -s --retry 5 --retry-delay 2 -r "${START}-${END}" -o "${PART_DIR}/${PART}" "$URL" &
    pids+=("$!")
done

FAIL=0
for pid in "${pids[@]}"; do
    wait "${pid}" || FAIL=1
done
if [ "${FAIL}" -ne 0 ]; then
    echo "[ERROR] One or more parts failed. Partial parts kept in ${PART_DIR} — rerun this script." >&2
    exit 1
fi

mkdir -p "${OUT_DIR}"
cat "${PART_DIR}"/part_* > "${OUT_FILE}"
rm -rf "${PART_DIR}"

ACTUAL=$(stat -c%s "${OUT_FILE}")
if [ "${ACTUAL}" -ne "${TOTAL}" ]; then
    echo "[ERROR] Size mismatch: got ${ACTUAL}, expected ${TOTAL}. Rerun this script." >&2
    exit 1
fi
echo "[OK] Downloaded ${ACTUAL} bytes to ${OUT_FILE}."
echo "[OK] scn.load(casp_version=12, casp_thinning=30) will now use this local file."
