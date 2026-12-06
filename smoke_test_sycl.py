#!/usr/bin/env python3
"""Smoke test for Strata SYCL server on Intel Arc B580."""
import argparse
import subprocess
import time
import urllib.request
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description="Strata SYCL smoke test")
    parser.add_argument("--engine", choices=["mock", "strata"], default="mock",
                        help="Engine type: mock (default, for CI) or strata (real inference)")
    parser.add_argument("--port", type=int, default=8080, help="Server port")
    args = parser.parse_args()

    port = args.port
    print(f"[smoke] Starting Strata SYCL server (engine={args.engine})...")
    cmd = ["python", str(ROOT / "engine/sycl/serve/server_intel.py"), "--engine", args.engine,
           "--config", str(ROOT / "serve-working.json"), "--port", str(port)]
    server_proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        stdout=open(ROOT / "smoke_server.log", "w"),
        stderr=subprocess.STDOUT
    )

    ready = False
    for i in range(30):
        time.sleep(2)
        try:
            req = urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
            if req.status == 200:
                body = json.loads(req.read().decode("utf-8"))
                print(f"[smoke] /health endpoint status: {body}")
                ready = True
                break
        except Exception:
            pass
        print(f"[smoke] Waiting for server startup ({i+1}/30)...")

    if not ready:
        print("[smoke] ERROR: Server failed to start within 60 seconds.")
        server_proc.terminate()
        sys.exit(1)

    # Verify /healthz endpoint
    try:
        hz = urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2)
        hz_body = json.loads(hz.read().decode("utf-8"))
        print(f"[smoke] /healthz endpoint: {hz_body}")
        assert hz_body["status"] == "ok"
        assert hz_body["max_context"] > 0
    except Exception as e:
        print(f"[smoke] WARNING: /healthz check failed: {e}")

    print("[smoke] Server is ready! Sending test completion request...")
    payload = json.dumps({
        "model": "strata-swift-iq3_xxs-2gpu",
        "messages": [{"role": "user", "content": "Hello!"}],
        "max_tokens": 20
    }).encode("utf-8")

    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"}
    )

    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            print("[smoke] Response received:", json.dumps(data, indent=2))
            assert "choices" in data and len(data["choices"]) > 0
            assert "usage" in data
            print("[smoke] SUCCESS: Expanded smoke test passed successfully!")
    except Exception as e:
        print(f"[smoke] ERROR during request: {e}")
        server_proc.terminate()
        sys.exit(1)

    print("[smoke] Shutting down server...")
    server_proc.terminate()
    server_proc.wait()

if __name__ == "__main__":
    main()
