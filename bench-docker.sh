#!/bin/bash
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

echo "Starting Strata server container for stress benchmarking on dual B580 GPUs..."
CONTAINER_ID=$(podman run -d --net=host --device /dev/dri \
  -v "$ROOT":/work:Z \
  --entrypoint bash \
  localhost/strata-sycl-b580:latest \
  -c "cd /work/strata-src && ./run-swift-iq3_xxs.sh")

cleanup() {
  echo "Stopping container $CONTAINER_ID..."
  podman stop "$CONTAINER_ID" >/dev/null 2>&1 || true
  podman rm "$CONTAINER_ID" >/dev/null 2>&1 || true
}
trap cleanup EXIT

echo "Waiting for server to become ready..."
for i in {1..60}; do
  if curl -s "http://127.0.0.1:8080/v1/models" >/dev/null 2>&1; then
    echo "Server is ready."
    break
  fi
  sleep 2
done

echo "Running automated stress benchmark inside container environment..."
podman exec -it "$CONTAINER_ID" bash -c "cd /work/strata-src && RUNS=5 WARMUP=1 MAX_TOKENS=128 python3 benchmark_stress.py"
