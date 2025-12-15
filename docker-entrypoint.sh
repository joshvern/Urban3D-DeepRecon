#!/usr/bin/env bash
set -euo pipefail

PORT="${PORT:-8501}"

# -----------------------------------------------------------------------------
# Optional reference-data bootstrap
# -----------------------------------------------------------------------------
# By default we ensure the NYC county building footprints are present under ./data
# so the app can run out-of-the-box in fresh containers.
#
# Disable by setting: SKIP_REFERENCE_DATA=1
SKIP_REFERENCE_DATA="${SKIP_REFERENCE_DATA:-0}"
SKIP_MODEL_ASSETS="${SKIP_MODEL_ASSETS:-0}"

if [[ "${SKIP_REFERENCE_DATA}" != "1" ]]; then
    echo "Checking reference data (NYC county building footprints)…"
    # Expect 5 *.gdb directories after extraction.
    gdb_count="$(find /app/data -maxdepth 2 -type d -name '*.gdb' 2>/dev/null | wc -l | tr -d ' ')"
    if [[ "${gdb_count}" -lt 5 ]]; then
        echo "Reference data missing (found ${gdb_count}/5 GDBs). Downloading/extracting…"
        python -u scripts/download_reference_data.py --nyc-counties --data-dir /app/data
    else
        echo "✓ Reference data present (${gdb_count} GDBs)."
    fi
else
    echo "Skipping reference data download (SKIP_REFERENCE_DATA=1)."
fi

if [[ "${SKIP_MODEL_ASSETS}" != "1" ]]; then
    echo "Checking model assets (SAM2 small)…"
    if [[ ! -f /app/configs/sam2.1/sam2.1_hiera_s.yaml || ! -f /app/sam2.1_hiera_small.pt ]]; then
        echo "Model assets missing. Downloading SAM2 small config+checkpoint…"
        python -u scripts/download_reference_data.py --sam2-small --app-dir /app
    else
        echo "✓ SAM2 small assets present."
    fi
else
    echo "Skipping model asset download (SKIP_MODEL_ASSETS=1)."
fi

echo "Starting Streamlit on port ${PORT}"
exec streamlit run dashboard.py \
    --server.port "${PORT}" \
    --server.address "0.0.0.0" \
    --server.headless true \
    --server.enableCORS false \
    --server.enableXsrfProtection true
