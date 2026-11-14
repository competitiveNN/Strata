#!/bin/bash
set -e
cd "$(dirname "$0")"

export SYCL_DEVICE_FILTER=level_zero
export ONEAPI_ROOT="/opt/intel/oneapi"
export PATH="$ONEAPI_ROOT/compiler/latest/bin:$ONEAPI_ROOT/mkl/latest/bin:$PATH"
export LD_LIBRARY_PATH="$ONEAPI_ROOT/compiler/latest/lib:$ONEAPI_ROOT/mkl/latest/lib:/opt/intel/oneapi/umf/1.1/lib:/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH"
export STRATA_IGNORE_HEADROOM=1

echo "Starting Strata server for benchmarking..."
python3 sycl/serve/server_intel.py \
  --engine strata \
  --config strata-swift-iq3_xxs.json \
  --port 8080 &
SERVER_PID=$!

echo "Waiting for server to start..."
for i in {1..30}; do
    if curl -s http://127.0.0.1:8080/v1/models >/dev/null 2>&1; then
        echo "Server is up!"
        break
    fi
    sleep 2
done

echo "Running benchmark test..."
python3 benchmark_test.py || true

echo "Stopping server..."
kill $SERVER_PID || true
wait $SERVER_PID 2>/dev/null || true
