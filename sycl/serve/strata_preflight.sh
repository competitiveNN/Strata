#!/usr/bin/env bash
# strata_preflight.sh: Pre-flight environment validation for Strata SYCL on Intel Arc B580
set -euo pipefail

echo "[preflight] Checking environment..."

if ! command -v podman &>/dev/null; then
    echo "[preflight] ERROR: podman not found. Install podman first."
    exit 1
fi
echo "[preflight] podman: OK"

if [ ! -d /dev/dri ]; then
    echo "[preflight] ERROR: /dev/dri not found. GPU passthrough unavailable."
    exit 1
fi
echo "[preflight] /dev/dri: OK"

CONFIG="${1:-serve-working.json}"
if [ ! -f "$CONFIG" ]; then
    echo "[preflight] ERROR: Config file not found: $CONFIG"
    exit 1
fi
echo "[preflight] Config: $CONFIG OK"

TOKENIZER=$(python3 -c "import json; print(json.load(open('$CONFIG')).get('tokenizer',''))" 2>/dev/null || echo "")
if [ -n "$TOKENIZER" ] && [ ! -e "$TOKENIZER" ]; then
    echo "[preflight] WARNING: Tokenizer path not found: $TOKENIZER"
fi

for var in SYCL_DEVICE_FILTER STRATA_IGNORE_HEADROOM; do
    if [ -z "${!var:-}" ]; then
        echo "[preflight] WARNING: $var not set (will use defaults)"
    fi
done

echo "[preflight] All checks passed!"
