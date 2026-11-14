#!/bin/bash
set -e
cd "$(dirname "$0")"

export SYCL_DEVICE_FILTER=level_zero
export ONEAPI_ROOT="/opt/intel/oneapi"
export PATH="$ONEAPI_ROOT/compiler/latest/bin:$ONEAPI_ROOT/mkl/latest/bin:$PATH"
export LD_LIBRARY_PATH="$ONEAPI_ROOT/compiler/latest/lib:$ONEAPI_ROOT/mkl/latest/lib:/opt/intel/oneapi/umf/1.1/lib:/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH"
export STRATA_IGNORE_HEADROOM=1

RUNS="${RUNS:-5}"
WARMUP="${WARMUP:-1}"
MAX_TOKENS="${MAX_TOKENS:-128}"
PORT="${PORT:-8080}"

echo "Starting Strata server for stress benchmark..."
python3 sycl/serve/server_intel.py \
  --engine strata \
  --config strata-swift-iq3_xxs.json \
  --port "$PORT" &
SERVER_PID=$!

cleanup() {
  echo "Stopping server..."
  kill "$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
}
trap cleanup EXIT

echo "Waiting for server to become ready..."
for i in {1..60}; do
  if curl -s "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
    echo "Server is up."
    break
  fi
  sleep 2
done

python3 benchmark_stress.py --url "http://127.0.0.1:${PORT}/v1/completions" --runs "$RUNS" --warmup "$WARMUP" --max-tokens "$MAX_TOKENS"
