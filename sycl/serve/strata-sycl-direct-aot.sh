#!/usr/bin/env bash
set -euo pipefail
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
cd /work/strata-src
exec ./build-sycl-aot/strata "$@"
