#!/usr/bin/env bash
# Direct execution of the SYCL engine (runs inside the strata-sycl-dev container).
# This is used when the server is already running inside the container.
set -euo pipefail

# Source oneAPI environment
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true

# The repo is at /work/strata-src (mounted from host)
cd /work/strata-src

# Engine binary (build-sycl-aot is the AOT-compile tree, which only builds parity/test
# executables and has no strata binary; the engine target is built into build-sycl)
exec ./build-sycl/strata "$@"
