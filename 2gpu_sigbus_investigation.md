# 2× Intel Arc B580 (SYCL) TP2 SIGBUS investigation — status

## Outcome (2026-10-12)
**The 2-GPU stall is FIXED, the SIGBUS is FIXED, and throughput is at/baseline.** The working configuration is
`STRATA_VERIFY_DEVICE_PLAN=0` + the deadlock fix (3 edits in verify.cpp) + `--stream-experts` + the mirror-all fix
(`generate.cpp:4782` `mirror_end = g.n_layers`). `PORT=8081 ./trials3.sh run-swift-iq3_xxs.sh <tag> 4` reliably
passes all 4 sequential requests at **~57 tok/s, 0 stalls, 0 SIGBUS** (mirrorall-3: 4/4, 57.1 tok/s, 100% hit).

## The deadlock fix (already merged)
`Verifier::capture()` / the launch line / `record_window()` now key on `ar_on()` (= `all_resident_ && !ar_off_`)
instead of `ar_off_` alone, and `run()` drops a stale doorbell graph from `exec_nr_[T]` (and symmetrically
a stale all-resident graph from `exec_[T]`) when the stage becomes all-resident. This killed the
~3 s periodic stall. stalls = 0 in every trial since.

## The SIGBUS (exit -7) — root cause and workaround
`STRATA_VERIFY_DEVICE_PLAN=1` (the E-6 "device plans every routed-expert-resident layer on the GPU"
path) is the trigger. Evidence:
- EAGER=1 (no graph capture/execution) still SIGBUS'd → not the graph path.
- DEVICE_PLAN=0 + EAGER=1 → SIGBUS became a hang → the device plan is the trigger.
- DEVICE_PLAN=0 alone (pre-fix) → the ORIGINAL periodic stall (watchdog "no progress for 45 s").
- DEVICE_PLAN=0 + deadlock fix → clean. All four token counts pass in isolation; 2/3 sequential
  4-request runs pass fully.

The device-plan path is opt-in and documented as "neutral on RIBPC 1-2 GPUs: off by default"
(verify.cpp ~line 723). `strata-swift-iq3_xxs.json` now sets it to "0".

## ~~Remaining: a ~1-in-3 flaky SIGBUS~~ — RESOLVED by `--stream-experts`
Run 1 of the last sweep failed on req1 (20 tok, the "Say hello" prompt) with exit -7 even with
DEVICE_PLAN=0. Runs 2 and 3 were fully clean. The flaky failure is prompt- and timing-dependent
(the failing engine log ends right after the previous request's completion, before any window line),
and it is NOT the device-plan path. `STRATA_WINDOW_SYNC=1` did not fix it. The engine log was the clue:
it warned the `xe` driver "faults on pageable host memory" and that setup configures it. The fix is the
engine flag **`--stream-experts`** (see "DECISIVE" section above) — 5/5 trials, 20/20 requests, 0 SIGBUS.

## Files
- `strata-src/sycl/src/core/verify.cpp` — the 3 deadlock fixes (edited).
- `strata-src/strata-swift-iq3_xxs.json` — 2-GPU config; `STRATA_VERIFY_DEVICE_PLAN` now "0".
- `run-swift-iq3_xxs.sh` — 2-GPU run script (port 8081).
- `run-swift-iq3_xxs-dp0.sh`, `strata-swift-iq3_xxs-dp0.json` — DEVICE_PLAN=0 variant.
- `run-swift-iq3_xxs-eager.sh`, `strata-swift-iq3_xxs-eager.json` — EAGER=1 variant.
- `run-swift-iq3_xxs-dp0eager.sh`, `strata-swift-iq3_xxs-dp0eager.json` — DEVICE_PLAN=0 + EAGER.
- `trials3.sh RUNSCRIPT TAG NREQ` — sequential-request harness (PORT env var, default 8082).
- `one-req.sh TAG ENVV MAX_TOKENS`, `one-req-prompt.sh TAG ENVV MAX_TOKENS PROMPT`,
  `tokencount.sh`, `prompts.sh` — isolation harnesses.
- Trial outputs: `trials3-final-2gpu.out`, `trials3-flakyrun-{1,2,3}.out`, `one-*.out`.

## DECISIVE: `--stream-experts` + mirror-all = stable 2-GPU at 57 tok/s (2026-10-12)

The ~1-in-3 flaky SIGBUS (DEVICE_PLAN=0, deadlock fix in place) was **not** the device-plan path and was
**not** fixed by `STRATA_WINDOW_SYNC=1` (trials3-ws-1.out: still flaky). The engine log was the clue: it warned
the `xe` driver "faults on pageable host memory" and that setup configures it. The fix is the engine flag
**`--stream-experts`**:

- `--stream-experts` builds a **pinned host mirror** of the routed experts that did not fit VRAM, so the GPU reads
  them over PCIe instead of faulting on the un-paged SSD-backed host copy. With it, **5/5 trials, 20/20 sequential
  requests, 0 stalls, 0 SIGBUS** (trials3-streamexperts-{1..6}.out).

- But `--stream-experts` alone **regressed throughput to ~8 tok/s** (vs 54 tok/s baseline). Root cause: the mirror
  was built **only for CUDA0's layers**. `generate.cpp:4776` read
  `const int64_t mirror_end = multi_gpu && !split_at.empty() ? split_at[0] : g.n_layers;`. CUDA1 holds layers
  18-47 (85% of lookups), and its misses had no pinned copy, so the pool computed them on the slow CPU path.

- **Fix: `mirror_end = g.n_layers`** — mirror all 20425 experts (34.19 GiB). Verified: **55.5–57.1 tok/s,
  99.2–100% hit rate, 0 stalls** (trials3-mirrorall-{1,2,3}.out; mirrorall-3 = 4/4, 57.1 tok/s, 100% hit).

## Final working config (`strata-swift-iq3_xxs.json`)
`gpu [0,1]`, `layer_split "18"`, port 8081, `STRATA_VERIFY_DEVICE_PLAN "0"`, `STRATA_WINDOW_SYNC "1"`,
`STRATA_SPIN_MAX "300000"`, `--pool-workers 13`, `--vram-reserve-mib 1024`, and `--stream-experts` in `args`.
Reproduce: `PORT=8081 ./trials3.sh run-swift-iq3_xxs.sh <tag> 4` → 4/4 passed, ~57 tok/s, 0 stalls.

## Files
- `strata-src/sycl/src/program/generate.cpp:4782` — `const int64_t mirror_end = g.n_layers;` (mirror-all fix).
- `strata-src/strata-swift-iq3_xxs.json` — final 2-GPU config (see above).
- Trial outputs: `trials3-mirrorall-{1,2,3}.out`, `trials3-streamexperts-{1..6}.out`,
  `trials3-ws-1.out`, `trials3-final-2gpu.out`, `trials3-flakyrun-{1,2,3}.out`, `one-*.out`.