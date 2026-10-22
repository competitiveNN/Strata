#!/usr/bin/env bash
# Direct execution of the SYCL engine (runs inside the strata-sycl-dev container).
# This is used when the server is already running inside the container.
set -euo pipefail

# Source oneAPI environment
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true

# The repo is at /work/strata-src (mounted from host)
cd /work/strata-src

# Engine binary: the AOT-compiled build-sycl-aot/strata carries the bmg-g21
# (Xe2 / Battlemage B580) XMX kernel set; the JIT build-sycl/strata carries the
# sub-group 8 Alchemist kernels whose Battlemage path STRATA_PF_XMX skips
# ("STRATA_PF_XMX ignored: this build has the sub-group 8 / 8x8x16 kernels...").
# Prefer the AOT engine on a Battlemage card (this box's 2x B580), fall back to JIT.
if [ -x ./build-sycl-aot/strata ]; then
    exec ./build-sycl-aot/strata "$@"
else
    exec ./build-sycl/strata "$@"
fi
