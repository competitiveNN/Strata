#!/bin/bash
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/strata-src"

export SYCL_DEVICE_FILTER=level_zero
export ONEAPI_ROOT="/opt/intel/oneapi"
export PATH="$ONEAPI_ROOT/compiler/latest/bin:$ONEAPI_ROOT/mkl/latest/bin:$PATH"
export LD_LIBRARY_PATH="$ONEAPI_ROOT/compiler/latest/lib:$ONEAPI_ROOT/mkl/latest/lib:/opt/intel/oneapi/umf/1.1/lib:/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH"
export STRATA_IGNORE_HEADROOM=1

echo "Starting Strata server on dual B580 GPUs..."
exec python3 sycl/serve/server_intel.py \
  --engine strata \
  --config strata-swift-iq3_xxs.json \
  --port 8080 \
  --open
