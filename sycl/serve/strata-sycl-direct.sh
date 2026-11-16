#!/usr/bin/env bash
# Direct execution of the SYCL engine inside the strata-sycl-dev container.
# The oneAPI runtime is set by the image's ENV (LD_LIBRARY_PATH), so no
# setvars.sh is needed -- and must not be run here: the image's /opt/intel
# level-zero copy is glibc-incompatible with this Ubuntu 24.04 base.
set -euo pipefail
cd /work/strata-src
exec ./build-sycl-aot/strata "$@"