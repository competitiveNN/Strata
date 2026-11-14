#!/usr/bin/env python3
"""Enhanced stress/regression and concurrency benchmark for Strata server (OpenAI-compatible /v1/completions)."""
import argparse
import json
import random
import time
import urllib.request
import urllib.error
import subprocess
from statistics import mean, median
from concurrent.futures import ThreadPoolExecutor, as_completed

def get_percentile(data, p):
    if not data:
        return 0.0
    sorted_data = sorted(data)
    k = (len(sorted_data) - 1) * (p / 100.0)
    f = int(k)
    c = int(k) + 1
    if c >= len(sorted_data):
        return sorted_data[-1]
    return sorted_data[f] + (k - f) * (sorted_data[c] - sorted_data[f])

def log_gpu_telemetry():
    try:
        res = subprocess.run(["xpu-smi", "discovery"], capture_output=True, text=True, timeout=2)
        if res.returncode == 0:
            print("[Telemetry] xpu-smi discovery success:")
            print(res.stdout.strip())
    except Exception:
        pass

def generate_scaled_prompt(target_tokens):
    # Generates a repeating prompt of roughly target_tokens word count
    base = "Quantum computing leverages quantum mechanics superposition and entanglement to solve complex computational problems. "
    words_per_rep = len(base.split())
    reps = max(1, target_tokens // words_per_rep)
    return base * reps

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
    if completion_tokens is None:
        completion_tokens = max_tokens
    if prompt_tokens is None:
        prompt_tokens = max(1, len(prompt.split()))
    return {
        "elapsed_s": elapsed,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "decode_tps": completion_tokens / elapsed if elapsed > 0 else 0.0,
    }

def run_concurrent_test(args, concurrency):
    total_requests = args.runs * concurrency
    print(f"Starting concurrent load test with {concurrency} threads, total {total_requests} requests...")
    t0_global = time.perf_counter()
    results = []
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [executor.submit(run_request, args.url, args.model, args.prompt, args.max_tokens, args.timeout) for _ in range(total_requests)]
        for fut in as_completed(futures):
            try:
                r = fut.result()
                results.append(r)
            except Exception as e:
                print(f"[ERR] Request failed: {e}")
    global_elapsed = time.perf_counter() - t0_global
    print(f"\n=== CONCURRENCY STRESS BENCHMARK SUMMARY (concurrency={concurrency}) ===")
    print(f"Total successful requests: {len(results)}/{total_requests}")
    print(f"Total time for all requests: {global_elapsed:.2f}s")
    if results:
        decodes = [r["decode_tps"] for r in results]
        elapseds = [r["elapsed_s"] for r in results]
        print(f"Decode tok/s: mean={mean(decodes):.2f} median={median(decodes):.2f} p95={get_percentile(decodes, 95):.2f}")
        print(f"Latency s:    mean={mean(elapseds):.2f} median={median(elapseds):.2f} p95={get_percentile(elapseds, 95):.2f} p99={get_percentile(elapseds, 99):.2f}")
    print("============================================")
    return results

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080/v1/completions")
    ap.add_argument("--model", default="strata")
    ap.add_argument("--prompt", default="Explain quantum computing in detail.")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--concurrency", type=int, default=1, help="Number of concurrent clients")
    ap.add_argument("--prompt-tokens", type=int, default=0, help="Scale prompt to approx N tokens for context load testing")
    ap.add_argument("--batch-stress", action="store_true", help="Run dynamic batching and memory fragmentation stress test")
    ap.add_argument("--batch-sizes", type=str, default="", help="Comma-separated list of batch sizes (concurrency levels) to test")
    args = ap.parse_args()

    if args.prompt_tokens > 0:
        args.prompt = generate_scaled_prompt(args.prompt_tokens)
        print(f"Scaled prompt generated: ~{args.prompt_tokens} prompt tokens.")

    print(f"Enhanced Benchmark: concurrency={args.concurrency}, runs={args.runs} (+{args.warmup} warmup), max_tokens={args.max_tokens}")
    log_gpu_telemetry()

    # Variable batch sizes endurance test
    if args.batch_sizes:
        sizes = [int(x.strip()) for x in args.batch_sizes.split(",") if x.strip()]
        for size in sizes:
            print(f"\n>>> Testing batch size (concurrency): {size}")
            run_concurrent_test(args, size)
        return

    # Dynamic batching and memory fragmentation stress test
    if args.batch_stress:
        print("Running dynamic batching and memory fragmentation stress test...")
        concurrency = args.concurrency if args.concurrency > 1 else 4
        total_requests = args.runs * concurrency
        prompt_lengths = [64, 256, 512, 1024, 2048]
        prompts = [generate_scaled_prompt(l) for l in prompt_lengths]
        print(f"Concurrency: {concurrency}, Total requests: {total_requests}")
        print(f"Using varied prompt lengths for fragmentation: {prompt_lengths}")
        t0_global = time.perf_counter()
        results = []
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = []
            for _ in range(total_requests):
                p = random.choice(prompts)
                futures.append(executor.submit(run_request, args.url, args.model, p, args.max_tokens, args.timeout))
            for fut in as_completed(futures):
                try:
                    r = fut.result()
                    results.append(r)
                except Exception as e:
                    print(f"[ERR] Request failed: {e}")
        global_elapsed = time.perf_counter() - t0_global
        print(f"\n=== DYNAMIC BATCHING / FRAGMENTATION STRESS SUMMARY ===")
        print(f"Total successful requests: {len(results)}/{total_requests}")
        print(f"Total time for all requests: {global_elapsed:.2f}s")
        if results:
            decodes = [r["decode_tps"] for r in results]
            elapseds = [r["elapsed_s"] for r in results]
            print(f"Decode tok/s: mean={mean(decodes):.2f} median={median(decodes):.2f} p95={get_percentile(decodes, 95):.2f}")
            print(f"Latency s:    mean={mean(elapseds):.2f} median={median(elapseds):.2f} p95={get_percentile(elapseds, 95):.2f} p99={get_percentile(elapseds, 99):.2f}")
        print("=====================================================")
        return

    if args.concurrency > 1:
        run_concurrent_test(args, args.concurrency)
    else:
        # Sequential runs with p95/p99 telemetry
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
        print("\n=== ENHANCED STRESS BENCHMARK SUMMARY ===")
        print(f"Successful runs: {len(ok)}/{args.runs}")
        if ok:
            decodes = [r["decode_tps"] for r in ok]
            elapseds = [r["elapsed_s"] for r in ok]
            print(f"Decode tok/s: mean={mean(decodes):.2f} median={median(decodes):.2f} p95={get_percentile(decodes, 95):.2f} max={max(decodes):.2f}")
            print(f"Latency s:    mean={mean(elapseds):.2f} median={median(elapseds):.2f} p95={get_percentile(elapseds, 95):.2f} p99={get_percentile(elapseds, 99):.2f}")
            decode_target = 40.0
            print(f"Decode target >= {decode_target} tok/s met (mean): {'YES' if mean(decodes) >= decode_target else 'NO'}")
        else:
            print("No successful runs.")
        print("==========================================")

if __name__ == "__main__":
    main()
