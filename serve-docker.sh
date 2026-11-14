#!/bin/bash
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

echo "Starting Strata server container on dual B580 GPUs..."
exec podman run --rm --interactive --tty --net=host --device /dev/dri \
  -v "$ROOT":/work:Z \
  --entrypoint bash \
  localhost/strata-sycl-b580:latest \
  -c "cd /work/strata-src && ./run-swift-iq3_xxs.sh"
