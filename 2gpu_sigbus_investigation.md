# 2× Intel Arc B580 (SYCL) TP2 SIGBUS investigation — status

## Outcome (2026-10-12)
**The 2-GPU stall is FIXED and the SIGBUS is FIXED.** The working configuration is
`STRATA_VERIFY_DEVICE_PLAN=0` + the deadlock fix (3 edits in verify.cpp) + `--stream-experts` + the mirror-all fix
(`generate.cpp:4782` `mirror_end = g.n_layers`).
`PORT=8081 ./trials3.sh run-swift-iq3_xxs.sh <tag> 4` reliably passes all 4 sequential requests with
**0 stalls and 0 SIGBUS** — confirmed live in `trials3-verify1.out` and `trials3-verify2.out` (4/4, stalls: 0).

**Throughput is VARIABLE, not a stable 57 tok/s** — see "Throughput" below. Measured range 4–57 tok/s,
tracking the expert-cache hit rate. This is NOT a 2-GPU regression: the 1-GPU baseline shows the same range.
Confirmed twice live (`trials3-verify1.out`, `trials3-verify2.out`): 4/4 passed, 0 stalls, 0 SIGBUS both times,
but decode ranged 4.3–53.1 tok/s across the four requests.

**Two levers that could pin throughput at ~55 tok/s were measured and REJECTED** — `--expert-cache 8000`
(the cache shrank instead of growing) and `--pcie-frac 0.6 / 1.0` (hit rate hit 100% and decode 38–53 tok/s,
but ~1 request in 4 dies with a hard `#267` GPU-timeout, exit -15). Neither is in the working config.
See "Throughput follow-up" at the bottom.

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

## Throughput: measured, not a stable number (2026-10-12)

Two different rates appear in the logs and they were conflated earlier:

| metric | where | meaning |
|---|---|---|
| `N generated in M ms (X tok/s)` | `strata serve:` line | engine-side decode rate for that request |
| `done: N tokens in S s (X tok/s)` | `[strata] done:` line | server-side, includes prefill + thinking + decode overhead |

Both are prompt-dependent (the model thinks before answering). The engine-side number is the honest decode rate.

**Measured 2-GPU (engine-side, 200-token request):**
- `trials3-mirrorall-1.out`: **55.5 tok/s** (99.2% hit, drafts 98/98)
- `trials3-mirrorall-2.out`: **21.3 tok/s** (90.1% hit, drafts 96/117)
- `trials3-mirrorall-3.out`: **57.1 tok/s** (100% hit, drafts 98/98)
- `trials3-verify1.out` (live): **10.5 tok/s** (75.9% hit, drafts 103/163)
- `trials3-verify2.out` (live, after harness fix): 20.0 / 53.1 / 39.2 / **4.3 tok/s** across the 4 requests
  (54.7% / 99.1% / 100% / 72.9% hit) — the variability is real, not a harness artifact

**Measured 1-GPU baseline (same model, port 8082):** also variable — `trials3-sigbus-1gpu3.out` **7.6 tok/s**
(55.9% hit), `stab-1gpu-test.out` 6.4 tok/s (43.9% hit) up to 53.9 tok/s (95.9% hit).

**The dominant factor is the expert-cache hit rate, not the GPU count:**
- 99–100% hit → **38–57 tok/s** (at/above the ~54 tok/s baseline)
- 88–93% hit → ~21 tok/s
- 55–78% hit → **4–13 tok/s**

The VRAM expert cache holds 4151 slots / 5.78 GiB against 20425 experts, so a prompt that routes to
under-cached experts spends much of decode on the slow path. Hit rate climbs across requests as the cache
warms (55% → 99% → 100% on the best run) but does not reliably reach 100% — it depends on the prompt.

**Follow-up attempted and REJECTED (2026-10-12, see "Throughput follow-up" below):** raising the expert-cache
size does not raise the cache (it shrank), and raising `--pcie-frac` to force the misses over PCIe does raise
the hit rate to 100% and decode to 38–53 tok/s — but introduces a new hard failure (`#267`, exit -15). Neither
is in the working config. Throughput stays prompt-dependent.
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
  Fixed 2026-10-12: derives the per-config log name instead of hardcoding the default one, and waits for the
  previous container to exit before launching and before declaring done (see "Throughput follow-up").
- `one-req.sh TAG ENVV MAX_TOKENS`, `one-req-prompt.sh TAG ENVV MAX_TOKENS PROMPT`,
  `tokencount.sh`, `prompts.sh` — isolation harnesses.
- Trial outputs: `trials3-final-2gpu.out`, `trials3-flakyrun-{1,2,3}.out`, `one-*.out`.

## DECISIVE: `--stream-experts` + mirror-all = stable 2-GPU (2026-10-12)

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

- **Fix: `mirror_end = g.n_layers`** — mirror all 20425 experts (34.19 GiB). Verified: **0 stalls, 0 SIGBUS
  in all trials**; decode rate depends on hit rate (see Throughput section), peaking at 57.1 tok/s / 100% hit
  in mirrorall-3 (4/4 passed).

## Final working config (`strata-swift-iq3_xxs.json`)
`gpu [0,1]`, `layer_split "18"`, port 8081, `STRATA_VERIFY_DEVICE_PLAN "0"`, `STRATA_WINDOW_SYNC "1"`,
`STRATA_SPIN_MAX "300000"`, `--pool-workers 13`, `--vram-reserve-mib 1024`, and `--stream-experts` in `args`.
Reproduce: `PORT=8081 ./trials3.sh run-swift-iq3_xxs.sh <tag> 4` → 4/4 passed, 0 stalls, 0 SIGBUS.
Expect decode 4–57 tok/s depending on the prompt's expert-cache hit rate (see Throughput section).

## Files
- `strata-src/sycl/src/program/generate.cpp:4782` — `const int64_t mirror_end = g.n_layers;` (mirror-all fix).
- `strata-src/strata-swift-iq3_xxs.json` — final 2-GPU config (see above).
- Trial outputs: `trials3-verify1.out`, `trials3-verify2.out` (live 2026-10-12 confirmations),
  `trials3-mirrorall-{1,2,3}.out`,
  `trials3-streamexperts-{1..6}.out`, `trials3-ws-1.out`, `trials3-final-2gpu.out`,
  `trials3-flakyrun-{1,2,3}.out`, `one-*.out`.
- Throughput-follow-up outputs (configs/logs deleted, outputs kept): `trials3-bigcache1.out`,
  `trials3-pcie1.out` .. `trials3-pcie4.out`.

## Throughput follow-up (2026-10-12): `--expert-cache` and `--pcie-frac` REJECTED; verify2 mixed

The follow-up ("pin decode at ~55 tok/s") was attempted with both candidate levers. **Neither went into the
config.** The experiment configs/run-scripts/logs were deleted afterwards; the harness outputs below remain.

### Harness bugs found and fixed in `trials3.sh`
1. The stall count read the **hardcoded** default log (`$SRC/strata-swift-iq3_xxs.log`), so custom-config trials
   reported another run's stall count. Fixed: derives `CFG_LOG` from the run script via
   `sed -n 's/.*--config \/work\/strata-src\/\([^"]*\)\.json.*/\1/p'`. (An earlier `\(.*\)` form over-captured
   past `.json`; `[^"]*` is correct.)
2. The harness killed the `docker run` client but never waited for the container to exit, so the next trial's
   `--replace` found it mid-shutdown. Three engine starts shared one log with VRAM free varying
   1497 → 585 → 1155 MiB, shrinking the expert cache and slowing everything. Fixed: a wait-loop for
   `strata-server` to disappear before launch *and* before declaring done.
3. Caveat on the older outputs: in `trials3-bigcache1.out`, `trials3-pcie1.out`, `trials3-pcie2.out` the
   `=== engine signals ===` block still shows the *default* log's stale content (identical digits to verify1),
   so for those three runs only the per-request `[strata] done:` lines are trustworthy. `pcie3`/`pcie4`
   (and `verify2`) were captured after the fix and their engine summaries are correct.

### `--expert-cache 8000` (bigcache) — no effect
4/4 passed, 0 stalls, but the cache *shrank* to **3989 slots** vs `auto`'s 4151, and decode was
51.7 / 8.6 / **9.9 tok/s** (hit 99.0 / 68.2 / 78.2%) — no better than verify1. Sizing code
(`generate.cpp` ~4300): `auto` = `(free - reserve) / blob`, then `min(..., profile.size())` — the routing
profile (2665 pairs for CUDA0) is the cap, not VRAM. Raising the number does not raise the cache.

### `--pcie-frac 1.0` (pcie1/2/3, shared config `strata-swift-iq3_xxs-pcie1.json`) — best throughput, new crash
`pcie-frac` forces a share of cache misses over PCIe instead of the CPU pool: req1 reports
`+49.6% of the routed experts over PCIe` (default config: ~3–9%). Best result seen, but unstable:
- **pcie1: 4/4 OK, 0 stalls, 100% hit every request, 13.2 / 42.8 / 50.6 / 53.1 tok/s** — the best run recorded.
- **pcie2: req3 FAILED** — `Unrecoverable native verification failure: verify: timed out at layer 1; its GPU
  waits were released but the GPU did not finish within 5 s (#267)` → exit -15, server auto-restart, req4 then
  16.0 tok/s. (req2 was 4.5 tok/s @ 93.2% hit — the PCIe path is not uniformly fast.)
- **pcie3: req3 FAILED** — same `#267`, at **layer 7** → exit -15; engine-side summary for that request was
  38.5 tok/s / 100% hit / drafts 98 of 98 before it died; req4 after restart: 40.2 tok/s @ 100% hit.

### `--pcie-frac 0.6` (pcie4) — same crash, lower frac does not help
req1 `+26.4% over PCIe` (so ~0.6 of the misses); **req4 FAILED** — `#267` at **layer 2** → exit -15.
Working requests reached 41.3 tok/s @ 99.9% hit (req3), so the upside is the same but the failure mode is too.

### The `#267` timeout is hard-coded — pcie-frac cannot be made safe by a timeout knob
`verify: timed out at layer N; ... did not finish within 5 s (#267)` comes from `verify.cpp:288`
`v->release_gpu_waits(5000)` — a fixed 5 s drain check, **not** tunable. `STRATA_RING_TIMEOUT_S`
(`verify.cpp:209`) is a separate 20 s doorbell wait and does not apply. Misses classify as
`kind=1` (PCIe/offload) instead of `kind=-1` (CPU pool) in `expert_source.cpp:2753`; forcing ~half the lookups
over PCIe overloads the GPU. Forcing all of them (`pcie-frac 1.0`) hits 100% hit rate but crashes ~1 request
in 4.

### `trials3-verify2.out` (default config, after the harness fix) — stable, throughput still mixed
4/4 passed, 0 stalls, 0 SIGBUS. Server-side decode: **20.0** (54.7% hit) / **53.1** (99.1%) / **39.2** (100%) /
then req4 dropped to **4.3 tok/s** (engine-side 4.2, 72.9% hit, drafts 48 of 124). So even the default config's
throughput is prompt-dependent on the last request — the variability is not an artifact of the experiment
configs.

### Status
Stability is solved (deadlock fix + `--stream-experts` + mirror-all + `STRATA_VERIFY_DEVICE_PLAN=0`).
Throughput remains **prompt-dependent (4–57 tok/s)** and tracks the expert-cache hit rate. Both levers that
could pin it at ~55 tok/s were measured and rejected:
- `--expert-cache` cannot exceed the routing-profile cap (cache shrank when raised).
- `--pcie-frac` raises hit rate to 100% and decode to 38–53 tok/s but introduces a hard `#267` GPU-timeout
  failure (~1 in 4 requests) that no tunable timeout can avoid.

Remaining unexplored levers (not attempted): an explicit non-`auto` `--expert-cache` value *below* the profile
cap; a `pcie-frac` between the default (~0.3, ~3–9% PCIe) and 0.6 to find a threshold before `#267`;
the unused VRAM (runs log 8–1542 MiB free after load).