#!/usr/bin/env python3
"""Simple stress/regression benchmark for Strata server (OpenAI-compatible /v1/completions)."""
import argparse
import json
import time
import urllib.request
import urllib.error
from statistics import mean, median


def run_request(url, model, prompt, max_tokens, timeout):
    payload = {"model": model, "prompt": prompt, "max_tokens": max_tokens}
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        result = json.loads(resp.read().decode("utf-8"))
    elapsed = time.perf_counter() - t0
    usage = result.get("usage") or {}
    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")
    # Fallback if server doesn't report usage
    if completion_tokens is None:
        completion_tokens = max_tokens
    if prompt_tokens is None:
        prompt_tokens = max(1, len(prompt.split()))
    return {
        "elapsed_s": elapsed,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "decode_tps": completion_tokens / elapsed if elapsed > 0 else 0.0,
        "prefill_tps_est": prompt_tokens / max(elapsed * 0.1, 1e-6),  # rough estimate if not reported
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080/v1/completions")
    ap.add_argument("--model", default="strata")
    ap.add_argument("--prompt", default="Explain quantum computing in detail.")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--timeout", type=int, default=120)
    args = ap.parse_args()

    print(f"Stress benchmark: {args.runs} runs (+{args.warmup} warmup), max_tokens={args.max_tokens}")
    results = []
    for i in range(args.warmup + args.runs):
        label = "warmup" if i < args.warmup else f"run {i - args.warmup + 1}/{args.runs}"
        try:
            r = run_request(args.url, args.model, args.prompt, args.max_tokens, args.timeout)
            tag = "WARMUP" if i < args.warmup else "OK"
            print(f"[{tag}] {label}: {r['elapsed_s']:.2f}s, completion={r['completion_tokens']}, decode={r['decode_tps']:.2f} tok/s")
            if i >= args.warmup:
                results.append(r)
        except Exception as e:
            print(f"[ERR] {label}: {e}")
            if i >= args.warmup:
                results.append(None)

    ok = [r for r in results if r]
    print("\n=== STRESS BENCHMARK SUMMARY ===")
    print(f"Successful runs: {len(ok)}/{args.runs}")
    if ok:
        decodes = [r["decode_tps"] for r in ok]
        elapseds = [r["elapsed_s"] for r in ok]
        print(f"Decode tok/s: mean={mean(decodes):.2f} median={median(decodes):.2f} min={min(decodes):.2f} max={max(decodes):.2f}")
        print(f"Latency s:    mean={mean(elapseds):.2f} median={median(elapseds):.2f} min={min(elapseds):.2f} max={max(elapseds):.2f}")
        # Targets (from project requirements)
        decode_target = 40.0
        prefill_target = 1400.0
        print(f"Targets: decode >= {decode_target} tok/s, prefill >= {prefill_target} tok/s (prefill measured separately)")
        print(f"Decode target met (mean): {'YES' if mean(decodes) >= decode_target else 'NO'}")
    else:
        print("No successful runs.")
    print("================================")


if __name__ == "__main__":
    main()
