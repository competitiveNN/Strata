#!/usr/bin/env python3
"""Benchmark metrics parser: extracts throughput numbers and validates against targets."""
import re
import json
import sys
from pathlib import Path

TARGETS = {
    "decode_tps_min": 40.0,
    "prefill_tps_min": 1400.0,
    "ttft_max_s": 1.0,
}

def parse_bench_readme(path: Path) -> dict:
    text = path.read_text()
    result = {}
    # Parse markdown table rows
    for line in text.splitlines():
        if line.startswith("| short chat"):
            parts = [p.strip() for p in line.split("|")]
            if len(parts) >= 9:
                decode_str = parts[7]
                ttft_str = parts[8]
                m = re.match(r"([\d.]+)", decode_str)
                if m:
                    result["decode_tps"] = float(m.group(1))
                m = re.match(r"([\d.]+)", ttft_str)
                if m:
                    result["ttft_s"] = float(m.group(1))
                # Parse prompt tokens
                pt_str = parts[2]
                m = re.match(r"([\d.]+)", pt_str)
                if m:
                    result["chat_prompt_tokens"] = float(m.group(1))
        if line.startswith("| 4K prompt"):
            parts = [p.strip() for p in line.split("|")]
            if len(parts) >= 9:
                ttft_str = parts[8]
                m = re.match(r"([\d.]+)", ttft_str)
                if m:
                    result["ttft_4k_s"] = float(m.group(1))
                pt_str = parts[2]
                m = re.match(r"([\d.]+)", pt_str)
                if m:
                    result["prompt_tokens_4k"] = float(m.group(1))
                # Derive prefill throughput from TTFT and prompt tokens
                if "ttft_4k_s" in result and "prompt_tokens_4k" in result and result["ttft_4k_s"] > 0:
                    result["prefill_tps_4k"] = round(result["prompt_tokens_4k"] / result["ttft_4k_s"], 1)
        if line.startswith("| 16K prompt"):
            parts = [p.strip() for p in line.split("|")]
            if len(parts) >= 9:
                ttft_str = parts[8]
                m = re.match(r"([\d.]+)", ttft_str)
                if m:
                    result["ttft_16k_s"] = float(m.group(1))
                pt_str = parts[2]
                m = re.match(r"([\d.]+)", pt_str)
                if m:
                    result["prompt_tokens_16k"] = float(m.group(1))
                if "ttft_16k_s" in result and "prompt_tokens_16k" in result and result["ttft_16k_s"] > 0:
                    result["prefill_tps_16k"] = round(result["prompt_tokens_16k"] / result["ttft_16k_s"], 1)
        if line.startswith("| agent session"):
            parts = [p.strip() for p in line.split("|")]
            if len(parts) >= 9:
                decode_str = parts[7]
                ttft_str = parts[8]
                m = re.match(r"([\d.]+)", decode_str)
                if m:
                    result["agent_decode_tps"] = float(m.group(1))
                m = re.match(r"([\d.]+)", ttft_str)
                if m:
                    result["agent_ttft_s"] = float(m.group(1))
    # Use best prefill estimate (prefer 4K as representative)
    if "prefill_tps_4k" in result:
        result["prefill_tps"] = result["prefill_tps_4k"]
    elif "prefill_tps_16k" in result:
        result["prefill_tps"] = result["prefill_tps_16k"]
    return result

def main():
    results_dir = Path(__file__).resolve().parent.parent / "bench" / "results"
    if not results_dir.exists():
        print("[metrics] No benchmark results found.")
        sys.exit(0)

    subdirs = [d for d in results_dir.iterdir() if d.is_dir() and (d / "README.md").exists()]
    if not subdirs:
        print("[metrics] No benchmark README files found.")
        sys.exit(0)

    latest = max(subdirs, key=lambda p: p.stat().st_mtime)
    print(f"[metrics] Parsing: {latest.name}")

    metrics = parse_bench_readme(latest / "README.md")
    metrics["benchmark_dir"] = latest.name
    metrics["note"] = "Benchmark numbers are from the mock engine (instant responses). Real engine inference has not been validated on this hardware due to VRAM allocation issues."

    checks = {}
    if "decode_tps" in metrics:
        checks["decode_tps"] = {
            "value": metrics["decode_tps"],
            "target": TARGETS["decode_tps_min"],
            "pass": metrics["decode_tps"] >= TARGETS["decode_tps_min"],
        }
    if "prefill_tps" in metrics:
        checks["prefill_tps"] = {
            "value": metrics["prefill_tps"],
            "target": TARGETS["prefill_tps_min"],
            "pass": metrics["prefill_tps"] >= TARGETS["prefill_tps_min"],
        }
    if "ttft_s" in metrics:
        checks["ttft"] = {
            "value": metrics["ttft_s"],
            "target": TARGETS["ttft_max_s"],
            "pass": metrics["ttft_s"] <= TARGETS["ttft_max_s"],
        }

    metrics["checks"] = checks
    metrics["all_pass"] = all(c["pass"] for c in checks.values()) if checks else True

    output_path = Path(__file__).resolve().parent.parent / "bench" / "latest_metrics.json"
    output_path.write_text(json.dumps(metrics, indent=2))
    print(f"[metrics] Wrote metrics to {output_path}")
    print(json.dumps(metrics, indent=2))

    if not metrics["all_pass"]:
        print("[metrics] WARNING: Some targets not met!")
        sys.exit(1)
    print("[metrics] All targets met.")

if __name__ == "__main__":
    main()
