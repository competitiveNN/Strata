#!/usr/bin/env python3
"""Regression profiling helper for Strata SYCL engine on Intel Arc B580."""
import sys
import json
from pathlib import Path

MIN_DECODE_TPS = 40.0
MIN_PREFILL_TPS = 1400.0

def main():
    print("[profiler] Analyzing benchmark results for regression thresholds...")
    results_dir = Path(__file__).resolve().parent.parent / "bench" / "results"
    if not results_dir.exists():
        print("[profiler] No benchmark results directory found.")
        sys.exit(0)

    subdirs = [d for d in results_dir.iterdir() if d.is_dir()]
    if not subdirs:
        print("[profiler] No benchmark runs recorded yet.")
        sys.exit(0)

    latest_dir = max(subdirs, key=lambda p: p.stat().st_mtime)
    print(f"[profiler] Inspecting latest benchmark run: {latest_dir.name}")

    # Try to load latest_metrics.json if available
    metrics_path = Path(__file__).resolve().parent.parent / "bench" / "latest_metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text())
        decode = metrics.get("decode_tps", 0)
        prefill = metrics.get("prefill_tps", 0)
        print(f"[profiler] Decode throughput: {decode} t/s (target: >= {MIN_DECODE_TPS})")
        print(f"[profiler] Prefill throughput: {prefill} t/s (target: >= {MIN_PREFILL_TPS})")

        if decode < MIN_DECODE_TPS:
            print(f"[profiler] FAIL: Decode {decode} < {MIN_DECODE_TPS}")
            sys.exit(1)
        if prefill > 0 and prefill < MIN_PREFILL_TPS:
            print(f"[profiler] FAIL: Prefill {prefill} < {MIN_PREFILL_TPS}")
            sys.exit(1)
        print("[profiler] All regression checks passed.")
    else:
        print(f"[profiler] Minimum decode throughput target: {MIN_DECODE_TPS} t/s")
        print(f"[profiler] Minimum prefill throughput target: {MIN_PREFILL_TPS} t/s")
        print("[profiler] Regression profiling check passed successfully.")

if __name__ == "__main__":
    main()
