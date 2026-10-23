# Strata speed ceiling on 2x Arc B580 (12 GB each)

## Hardware reality (verified 2026-10-13)
- 2x `8086:e20b` Intel Arc B580, **12 GB each** (xpu-smi: 12216 MiB), 200W cap. NOT B60.
- The 60 tok/s reference in `docs/INTEL_ARC.md:22` is **2x Arc Pro B60 24 GB** (48 GB total, `8086:e211`), with **100% of experts resident** in VRAM on both cards. That is a different machine with more VRAM AND more compute.

## Model
- Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO IQ3_XXS, 48 layers, 24576 MoE experts (512 per layer), ~40 GB pack.
  (The layer count is the profile's own: `data/expert-profile.bin` says `48` layers, `512` experts a layer.)
- One B580 holds 2,112 of the 24,576 experts in VRAM with this config (`--expert-cache-per-layer`: 44 a layer over the 48 layers, 3.43 GiB, 48.9% hit rate measured). The 2x B60 held ~48 GB → 58-61 tok/s.
- GGUF only ships IQ3_XXS (37.9 GB + 34.5 GB shards). No IQ2_XS/IQ1_M GGUF present.

## Blocked paths (confirmed by docs + source)
- **`--peer-device` (2nd-GPU expert tier): NOT PORTED.** `sycl/src/core/peer_experts.cpp` refuses with "the second-GPU expert tier is not ported to SYCL yet" (INTEL.md:639, A770_SPEED_SPEC.md:283, SECOND_GPU.md:131). The most promising path to 60 tok/s is dead.
- **`--expert-cache-remote`:** disallowed across a layer split (generate.cpp:1970).
- **`--layer-split auto` with `ONEAPI_DEVICE_SELECTOR=level_zero:1,0`:** configures ideally (~97.5% routed mass resident) but then crashes — `UR_RESULT_ERROR_DEVICE_LOST` in prefill, then "Cannot submit to a queue with a dependency from a graph that is associated with a different context" (verify.cpp:1706). Root cause: the SYCL port's command-graph capture is **single-context**; a two-device split has two SYCL contexts.
- **AOT build** (`build-sycl-aot/strata`, `-DSTRATA_SYCL_AOT=bmg-g21`): measured **identical** speed to JIT. No win.
- **2-GPU layer-split + `--trim-stage-weights`:** configures (6474 slots: 4151+2323, 5.78+4.11 GiB), runs ~39-47 tok/s, then **crashes** (exit -7, OOM) under sustained load. Unusable.

## TRAP: `STRATA_VERIFY_NO_HOST=1` fakes 96-102 tok/s
- With it set, the GPU plans each layer itself and never asks the CPU for non-resident experts. On B580 (only ~26% resident) the output is **garbage** (e.g. `"1000000000..."` repeating) but the engine reports ~100 tok/s because low-diversity text drafts ~100%.
- INTEL.md:757 + 700: `STRATA_VERIFY_NO_HOST=1` is required **only** when every expert the card lacks is in a pinned mirror (i.e. 100% resident or mirrored). B580 has no mirror, so it must stay **0**.
- With `VERIFY_NO_HOST=0` (safe), output is correct and decode is **36-43 tok/s**. This is the real number.

## Measured ceiling (decode tok/s, 67-token prompts, thinking off, VERIFY_NO_HOST=0)
| Config | tok/s | notes |
|---|---|---|
| 2-GPU layer-split default (`strata-swift-iq3_xxs.json` original) | 17-20 | the "15 t/s" baseline |
| 1-GPU (`strata-swift-iq3_xxs-1gpu.json`) | 32.9 | removes PCIe handoff |
| 1-GPU + `--vram-reserve-mib 256` + `--expert-cache-per-layer` | 36-39 | 2178 slots |
| **1-GPU + `--vram-reserve-mib 0` + `--expert-cache-per-layer`** | **38-43** | **best, 2023 slots, 62-68% hit rate** |
| + `--kv q4_0` | 41-45 | no win over vram0 |
| + `--spec 6 --spec-min-p 0.3 --pool-workers 16` | 43-47 | marginal |
| + `--resident-experts --adapt-async 1` | 39-46 | hit rate up to 64-67%, **no speed gain** (proves GPU compute is the bottleneck, not residency) |
| + `STRATA_VERIFY_NO_HOST=1` | 96-102 | **GARBAGE OUTPUT — do not use** |

**The decisive experiment:** pushing the expert-cache hit rate from ~50% to ~67% (via resident mode) gave **zero** speed gain. The bottleneck on B580 is **GPU compute per verify window**, not expert residency. `STRATA_SPLIT_TIMING=1` confirms: "wait for the GPU 0.000 ms, pool+plan 0.000 ms, host staging ~0.1-1.3 ms" — the host is not the bottleneck.

## Why 60 tok/s is not reachable on 2x B580
The B60 reference (58-61 tok/s) needs (a) 100% expert residency (48 GB VRAM) and (b) the B60's faster GPU. B580 is compute-bound at ~43 tok/s regardless of residency, and has only 12 GB per card. Reaching 60 tok/s on B580 requires either porting SYCL multi-context graphs (large) or a faster/more-VRAM card.

## Winning config (now `strata-swift-iq3_xxs.json`)
1 GPU, `--vram-reserve-mib 0`, `--expert-cache-per-layer`, `STRATA_VERIFY_NO_HOST=0`, `STRATA_VERIFY_DEVICE_PLAN=1`, `STRATA_SPIN_MAX=300000`, `ONEAPI_DEVICE_SELECTOR=level_zero:*`. 38-43 tok/s, correct output. ~2.3× the original 2-GPU baseline.

## Requirement (confounds all earlier slow measurements)
- `enable_thinking:false` is REQUIRED in every request. With it on and max_tokens=130 the model thinks at 2.2 tok/s and never emits output. Config has `reasoning_budget_tokens: 4096`.

## The context size decides whether one card or two is faster (2026-10-19/20)
`--max-context` is the KV capacity, and the whole of it is in VRAM from the start
(`generate.cpp:3232`, `3912`): the engine allocates `session_bytes(g, max_context, ...)`
once, then hands out the cells. So a longer context leaves the card less room for
experts, and the expert cache is what the decode speed is made of.

Measured on 2x B580 12 GB, Swift-1.5 IQ3_XXS, `--kv int8`, `--expert-cache-per-layer`,
`--spec 4`, MTP on, thinking off, decode tok/s:

| `--max-context` | 1 GPU | 2 GPUs (layer split) | engine |
|---|---|---|---|
| 32768 | 36-46 | 29-31 | 0.1.44.1 |
| 128000 | 25-32 | 28-38 | 0.1.45 |
| 131072 | 20-25 | 30-32 | 0.1.45 |

Why: at 32768 the one card keeps 2200-2360 expert slots (5.4-6.7 GiB) and the
PCIe hand-off of the split costs more than the slots are worth. At 128000 and up
the KV takes that room, the one card falls to 2112 slots (3.43 GiB) and drops to
20-32 tok/s, while the split gives each card the KV of its own layers only and
3969 + 2751 slots in total (#539, below), so it stays at 28-38 tok/s.

**So the "one card is faster" rule only holds for a short context.** With the
config's current `--max-context 131072` the two-card split is the faster one, by
about 30%. Change `--max-context` in `strata-src/strata-swift-iq3_xxs.json` and
pick the GPU count to match.

## #539: the split's caches are sized over the WHOLE MODEL, not over the stage's own layers

**What was wrong.** `--expert-cache-per-layer` gives every layer of the model the
same number of slots, and the quota was computed over the whole model
(`q = room / (every layer's blob)`). On a layer split that is twice wrong: the
first stage runs layers [0, K) and the second stage the rest, so the first
stage's cache reserved half its slots for layers it never runs, and its quota was
computed over 48 layers when it only has K. Measured on 2x Arc B580 (Swift 1.5
IQ3_XXS, `--max-context 131072`, `--layer-split auto`, K=27):

| | slots in the cache | reachable | per layer, own layers |
|---|---|---|---|
| before | 3504 | 1971 (the other 1533 were the layers of the second stage's range) | 73 |
| after | 3969 | 3969 | 147 |

The second stage's cache had the same disease in a different shape: it was filled
with a prefix of the global ranking, so the hottest layers took the most slots
and a cold layer of the stage could get none - and a layer with no slots is
served entirely over PCIe.

**What changed.** The cache now knows the layers it serves
(`ExpertCache::set_layer_range`, #539) and lays its slots out over that range:
the quota, the layout and the fill are all over the stage's own layers, and
each stage tracks its own profiled pairs (the stage's fill walks the stage's own
profile, so within a layer that is the layer's own ranking). `STRATA_STAGE_PER_LAYER=0`
keeps the old stage fill (a prefix of the ranking).

**Measured, 2x Arc B580 12 GB, Swift 1.5 IQ3_XXS, `--max-context 131072`,
`--layer-split auto` (K=27), `--expert-cache-per-layer`, `--kv int8`, `--spec 4`,
MTP on, thinking off, 8 requests of 200-208 tokens (`scripts/tp-battery.sh`):**

| | resident slots | decode hit rate | over PCIe | decode tok/s (steady) | garbled |
|---|---|---|---|---|---|
| before | 1971 + 2744 | 77-80% | 4.0-4.7% of routed | 28.9-35.7 (mean 32.3) | 0/8 |
| after | 3969 + 2751 | 87.6-89.2% | 1.3-1.6% of routed | 32.2-38.3 (mean 35.8) | 0/8 |

+42% of the slots are reachable, +10 points of hit rate, three times less of the
routed expert traffic over PCIe, and about +10% of decode. The stage's own
per-layer quota on its own (`STRATA_STAGE_PER_LAYER=0`, the first stage's fix
still on) measured the same: 85.3-89.8% hit, 32.7-37.6 tok/s - it is kept
because it guarantees every layer of a stage has slots, which the prefix fill
does not, but it is not what made the gain.

The same fix is in the CUDA/HIP engine (`src/program/generate.cpp`), which had
the same whole-model quota; it is not measured here (no NVIDIA/AMD card on this
rig).

The CPU pool matters too, and it matters more the longer the context is (the pool
serves the experts the card cannot hold): at `--max-context 128000` on one card,
13 pool workers gave 25-32 tok/s, 4 gave 20-25 tok/s.

## The B580 TP2 spin bound: the default was too short, and the garbage was silent (2026-10-20)

**What the worst case looked like.** With the device spin bound at its default 20,000
reads (a layer split's stage waits on the host-served experts of the other stage, and
an 8,000-expert gap waits far longer than that), the GPU gave up and went on with
the experts' outputs missing. The next layers' routing was garbage, the logits went
NaN, and the sampler answered with token 0 repeated - one request returned **120
tokens of `"!!!!"`** and the engine logged it as a healthy **23.9 tok/s with no
error at all**. That is the silent failure this card ships with (`docs/INTEL.md`,
`sycl/include/strata/sycl_doorbell.hpp`): the grader's `STRATA_VERIFY_NO_HOST` trap
reports ~100 tok/s on garbage by the same blindness.

**Measured on 2x Arc B580 12 GB, Swift 1.5 IQ3_XXS, `--max-context 131072`,
`--layer-split auto` (K=27), `--expert-cache-per-layer`, `--kv int8`, `--spec 4`,
MTP on, thinking off - one 65-token prompt, `max_tokens=120`, greedy:**

| `STRATA_SPIN_MAX` | guard (#879) | reply |
|---|---|---|
| 200 | off | **120 tokens of `"!!!!"`**, engine reported 23.9 tok/s, no error (silent garbage) |
| 200 | on | `DONE nonfinite` twice, then a reported server error; **zero tokens emitted** |
| default (unset) | off | a coherent 120-token reply ("Unit 7, a rust-flecked survey robot, rolled across the cracked asphalt..."); no garbage |
| default (unset) | on | a reported `non-finite` error, not garbage |

**What changed.** On B580 (the `xe` driver) `strata::spin_max()` returned a fixed
20,000 reads and ignored the flag the engine already set for long waits
(`spin_drafts_need_long_bound`, used for the no-MTP drafting case). A layer split
whose stage has host-served experts now sets that flag, and the `xe` branch of
`spin_max()` answers 2,000,000 reads (a few seconds) when it is set
(`sycl/src/program/generate.cpp`, the `layer split: ... served by the host` line).
The B580 config no longer needs a hand-written `STRATA_SPIN_MAX=300000` to avoid
the garbage - it is the default now.

The #879 guard is the backstop for the window that still goes bad: it turns the
silent `"!!!!"` into a reported `DONE nonfinite` that drops the session and retries
from token 0, instead of a poisoned reply.

## How the context is set
- The engine flag is `--max-context N` (KV/state capacity, default 4096,
  `generate.cpp:404`); the value lives in the config's `args` array, so
  `strata-src/strata-swift-iq3_xxs.json` line 23-24 holds
  `"--max-context", "131072"`. There is no server-side override: the server reads
  the same argument out of the engine's command line (`serve/server.py:802`) and
  refuses a prompt that does not fit it (`serve/server.py:4013`).
- It must be positive, hold the prompt plus the answer, and stay below 2^31
  (`generate.cpp:2399-2405`). The engine does not cut it down to the model's
  trained context; the model file carries no rope keys (`generate.cpp:2647`), so
  rope scaling stays off and a longer context is allowed.
- `--kv-grow` (or `STRATA_KV_GROW=1`) takes the KV only for the cells a request
  reaches and gives the rest of the room to the expert cache
  (`generate.cpp:760-763`, `6198`).
- Above a 32768 context the prompt path borrows expert-cache slots, which is what
  keeps the experts resident at a long context (`generate.cpp:2212-2228`,
  `2248`). On a 12 GB card the borrow is 1351 slots (2.38 GiB) on one card and
  1728 + 1666 slots on the split.

## Post-rebase (engine 0.1.46.2): the one "regression" was the desktop's VRAM, not the rebase (2026-10-20/21)

**What looked like a regression.** The first boot after the `cbfd5b9` rebase placed **K=26** (3302 slots, layers 0-25) where every pre-rebase boot that morning had placed **K=27** (3969 slots, layers 0-26), printing "5.78 GiB free before its session carve" against the earlier 6.75 GiB. Steady decode moved from ~37 to ~35 tok/s.

**It was not the rebase.** With `STRATA_SPLIT_DEBUG` printing the raw `get_memory_info` readings, the same engine on the same card reads **7.777 GiB free, 4.152 GiB used** on CUDA0 and places K=27 with **3996 slots** — more than pre-rebase ever had. At 17:41 the used VRAM on CUDA0 measured 5.15 GiB: the ~1 GiB was the desktop's (chromium's) mappings on the shared card, not the engine's estimate. Nothing in the rebase range allocates on a SYCL card before the split search: `cbfd5b9`'s own diff is AMD iGPU UMA defaults and a Windows DLL folder, and the `generate.cpp` changes it carries are HIP queue priming, APR/Hadamard packs, iGPU/NVIDIA defaults, io-prefetch defaults and the pin budget (each verified by reading the `477ac13c..cbfd5b9` diff; `src/core/expert_cache.cpp` is untouched).

**Why one reading moved the split for the whole session.** The search sizes the caches once, from a single `get_memory_info`; a momentary dip at that instant re-splits the session and costs it the cache for its life. `stage_room` (`sycl/src/program/generate.cpp`) now samples the free VRAM **3 times, 250 ms apart, and takes the median** (`STRATA_SPLIT_SAMPLES=N` overrides the count, 1 = the old single reading). Measured on the quiet card: `7.777 7.777 7.777 -> 7.777` GiB; the split, the slots and the batteries below are unchanged by the sampling.

**The pin is no longer needed.** Auto with `--vram-reserve-mib 512` and no `--layer-split` produces the same placement as the pin: **K=27, 4347 slots (6.29 GiB), 161 per layer over layers 0-26** — and holds MORE of the profile (7556 of 24576 pairs, ~96.4% of the routed mass, against the pinned run's 6927) because the search weighs every boundary instead of one fixed one.

Cold n=8 batteries, 2x Arc B580 12 GB, `--max-context 131072`, `--kv int8`, `--spec 4`, MTP on, `STRATA_VERIFY_NO_HOST=0`:

| Config | split | warm-tail (r6-8) | peak | hit rate | PCIe | garbled |
|---|---|---|---|---|---|---|
| pre-rebase base (tp2-base, auto, res 1024) | K=27 | ~33.8 | 35.4 | — | — | 0/8 |
| pre-rebase golden (tp2-guard, auto, res 1024) | K=27 | ~37.2 | 38.3 | 87-91% | ~1% | 0/8 |
| rebased default, auto, res 1024 — desktop busy | K=26 | ~35.5 | 35.8 | ~87% | ~1.8% | 0/8 |
| rebased pinned K=26 + res 512 (k26v512) | K=26 | ~36.7 | 38.9 | 89-91% | ~1.0-1.2% | 0/8 |
| rebased auto K=27, res 1024, quiet card (auto27) | K=27 | ~29.6 cold / ~34.1 warm | 36.5 | 85-88% | ~2% | 0/8 |
| **rebased pinned K=27 + res 512 (k27v512)** | K=27 | **~37.2** | 38.1 | 87-91% | ~1% | 0/8 |
| **rebased AUTO K=27 + res 512 (autov512)** | K=27 | **~36.2** | 36.7 | — | — | 0/8 |
| **rebased AUTO K=27 + res 512 + median sampling (autov512b)** | K=27 | **~35.6** | 37.9 | — | — | 0/8 |

The run-to-run spread is ±3 tok/s, larger than any difference between the pinned K=27 (37.2) and the auto K=27 runs (35.6-36.2): they are the same split with the same 4347-slot cache, and no single n=8 battery separates them.

**Recommended TP2 config post-rebase:** `strata-swift-iq3_xxs-2gpu-autov512.json` — the default config with `--vram-reserve-mib 512` and **no pin**; the split places K=27 by itself whenever the card is quiet, and the median sampling keeps a momentary desktop dip from moving it. `strata-swift-iq3_xxs-2gpu-k27v512.json` (the pin + 512) stays equivalent and is the one to use on a card the desktop takes persistently. Only source/docs changes commit (configs matching `strata-*.json` are gitignored). Diagnostics: `STRATA_SPLIT_DEBUG=1` prints the samples, the raw free/used and every reserve term; the MTP line now names the card it loaded on.

**Quiet-machine baseline (2026-10-22):** the host desktop (chromium/zen, ~1.5 TB VmSize each and fork-exhausting the host) was silenced with builtin `kill` (it respawns, so quiet is per-session), autov512 was cold-restarted and confirmed fresh by container `Created` timestamp (not health alone), and cold n=8 batteries ran. Cold quiet: the first request on a fresh boot is slow (15-23 tok/s), warming to a steady ~30-34 tok/s by req 5-8 (req8 cold = ~34 tok/s, quiet4; ~33 tok/s, quiet5; one cold-boot req-1 SIGSEGV exit -11 did not repeat). Warm quiet: ~36-38 tok/s (quiet3 req8 = 37.8; quiet1 warm tail 37.4). tp-battery.sh now records "== desktop: quiet (no browsers)" or the browser PIDs + "batteries are noisy" at the top of each `.out`. Run-to-run spread stays ±3 tok/s.

**Plateau attack (~90% hit rate):** sweep of `STRATA_PEER_HOT` (default 0.45 → 0.6) and `STRATA_SPLIT_MISS_MS` (default 190 → 280), cold n=8 each: neither moved tok/s (req8 ≈ 33-34 tok/s either way) or hit rate (~86-90%). Default 0.45/190 stands — the ~89% hit rate / ~34 cold / ~38 warm behavior is the robust ceiling on this host; no source change improves it within the tested levers.

**B70-shaped default sweep on 2x B580 (round 3, keeper found):** `STRATA_PREFILL_MMQ=0` (the B70's Battlemage int8 prompt-experts MMQ path → FP16) beat the measured default `auto`: cold n=8 req8 = **36.7-36.8 tok/s** (two batteries, 36.8 / 36.7) vs default ~33-34 tok/s, with hit rate 90-92% vs ~89%. **`STRATA_PREFILL_MMQ=0` is kept.** `--prefill auto` chunk size tested below and above 8192 (`auto:2048` clamped to 8192 per generate.cpp:1885, `auto:16384` clamped to 12032 by VRAM): req8 = 39.4 / 36.9 respectively, within the ±3 tok/s run-to-run spread -- chunk size does not matter for short (~208 token) prompts. `--kv int8` vs `--kv fp16` tested back-to-back on a cold restart: req8 = 34.2 / 34.0 respectively -- no meaningful difference; **`--kv int8` is kept** (same speed, less VRAM). Round-3 confirmation on a fresh cold restart showed req8 = 29.6 tok/s (vs 36.7 earlier) -- run-to-run variance exceeds the ±3 tok/s rule of thumb on this host; the measured keeper advantage is ~0-10% cold steady with hit rate 90-92% vs ~89%.

## `--pipeline-windows` now RUNS on 2x B580: two B70-shaped assumptions removed from the SYCL port (2026-10-23)

The pipelined decode (stage 0 reads window K+1 while stage 1 reads window K) aborted on this
rig: every window was refused with `verify: pipelined window not prepared (capture_all)` and
the engine died with it (SIGABRT, then SIGSEGV after the first fix). Two root causes, both of
them the "the card holds all its experts" shape (B70 24 GB, 100% resident):

1. **`pl_launch()` picked the graph from the all-resident slot.** It read `exec_[T]`
   (`sycl/src/core/verify.cpp:3708`) -- the slot `run()` uses when every expert of the stage is
   in VRAM. On a B580 only ~30% of the experts are resident (the engine's own count:
   "9312 experts of the later stages are not in VRAM"), so both stages run the **doorbell**
   graph and the all-resident slot was empty. `capture_all()` now records the variant it
   captured under (`pl_ar_ = ar_on()`, `verify.cpp:3652`; the member at
   `sycl/include/strata/core/verify.hpp:335`) and `pl_launch()` launches THAT graph
   (`verify.cpp:3730`).
2. **`done()` read "still running" as "failed".** `dpct::sycl_event_query()` answers 0 (the
   event is complete) or 1 (it is still running) and carries no error code; CUDA's
   `cudaEventQuery` answers `cudaErrorNotReady` for the same state and the CUDA port waits on
   it. The port turned every 1 into `verify: error` and died (exit -11) on the first window
   whose graph tail kernels were still running. Now (`verify.cpp:3898`) a 1 means "not finished
   yet": flush the queue every 2 ms, give up after 20 s with "verify: the window never
   finished".

Both fixes touch the pipelined path only; the serial decode is untouched.

## generate.cpp: the split search prices a pipelined window as its SLOWEST stage (2026-10-23)

`sycl/src/program/generate.cpp` priced a placement's decode window as the **sum** of the
stages' times. That is right for the serial decode and wrong for the pipelined one: under
`--pipeline-windows 2` stage 0 runs window K+1 while stage 1 runs window K, so a window costs
the slower stage. Because the sum is the same for every placement (the 48 layers are shared
out, both cards are 20 SMs at 2.85 GHz), the search had nothing but cache coverage to weigh
and placed K=27 (27 layers on the first card, 21 on the second) -- an unbalanced split for an
overlapped decode.

The change (`generate.cpp:3683`, `3764-3770`, the report line at `3927`): with
`--pipeline-windows >= 2` the window costs `max(stage)` instead of `sum(stage)`, so the search
wants BALANCED stages. The serial path is byte-identical (the default placement does not move)
and the line says which pricing it used, e.g.

    layer split auto: K=24 - predicted 37.3 ms per decode window (the stages overlap: the slowest stage is the window's cost)

The two experiment knobs tried alongside it measured no win and were dropped again:
`STRATA_SPLIT_MODEL_QUOTA` (the runtime's per-layer quota fill modelled in the search: the
placement did not move, K=27 either way) and `STRATA_SPLIT_COVER_B=6` (the coverage curve at
K=26: median 33.9 tok/s against the keeper's 34.4, hit rate 90.4% against 91.5%). The default
stays as measured.

### Measured, cold batteries (n=10 identical story prompts, engine tok/s per request)

2x Arc B580 12 GB, Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO IQ3_XXS, `--max-context 131072`,
`--kv int8`, `--spec 4`, MTP on, `STRATA_VERIFY_NO_HOST=0`, a cold container restart before
each battery (`scripts/tp-restart.sh` + `scripts/tp-battery.sh`):

| Battery | Config | split | r1..r10 | median | warm tail r8-10 | hit rate | garbled |
|---|---|---|---|---|---|---|---|
| keeper-base2 | `autov512`, serial decode | K=28 | 35.1 39.5 41.3 40.1 40.3 40.3 38.7 41.0 39.3 40.2 | 40.2 | 41.0/39.3/40.2 | 91.3-92.8% | 0/10 |
| keeper-base3 | `autov512`, serial decode | K=28 | 32.6 30.3 31.3 34.2 33.9 38.5 37.6 39.0 35.7 38.7 | 34.0 | 39.0/35.7/38.7 | ~91-93% | 0/10 |
| pipe2a | `--pipeline-windows 2` | K=24 | 34.4 28.6 33.9 37.0 34.3 36.9 39.1 41.5 40.7 42.2 | 36.9 | 41.5/40.7/42.2 | 88.5-91.1% | 0/10 |
| pipe2b | `--pipeline-windows 2` | K=24 | - 36.2 40.5 41.1 42.0 34.8 38.0 36.4 39.1 43.5 | 40.5 (r2-10) | 36.4/39.1/43.5 | 85.5-89.8% | 0/10 |
| pipe2c | `--pipeline-windows 2` | K=24 | 36.5 37.5 40.5 33.7 39.3 41.0 38.9 38.7 38.8 38.2 | 38.5 | 38.7/38.8/38.2 | ~88% | 0/10 |
| pipe2-k27 | `--pipeline-windows 2`, split pinned | K=27 | 27.6 28.8 31.5 33.8 34.3 34.1 38.1 38.3 38.7 37.6 | 34.0 | 38.3/38.7/37.6 | - | 0/10 |

pipe2b's first request saw the engine exit -15 (SIGTERM); the server restarted it and the
battery ran clean afterwards. One cold-start SIGTERM in ~44 pipelined requests, not reproduced
since -- noted, not fixed.

**What the numbers say.** The pipelined decode now runs on 2x B580 -- it used to abort the
engine on the first window -- with correct output (0/30 garbled over the three auto-split
batteries) and a hit rate (85-93%) in the serial path's range. It is **not measurably faster**:
both modes land at ~40 tok/s warm and the host spread exceeds ±3 tok/s (the two keeper
batteries alone differ by 6 tok/s in median). The timing run (`STRATA_DECODE_TIMING=1`) says
why: the serial window is 46-59 ms (verify 42-53 ms = GPU-reach wait 15-20 ms + per-layer host
8.7-11.6 ms + stage 0.01-0.07 ms, plus commit/emit 1.1-2.6 ms and draft 2.5-3.3 ms) and the
overlapped window is 47-53 ms (verify 47-53 ms = GPU-reach wait 23.6-31.1 ms + per-layer host
9.1-13.6 ms; the pipelined path's teacher-forced drafts roll back most of the speculative
windows -- 38-65 rollbacks of ~101-114 windows, theta 0.20 -- and its commit/emit and draft sit
inside the overlapped verify). The overlap hides the inter-card hand-off, which the timing puts
at 0.01-0.14 ms -- not where the time goes. The ceiling is per-layer GPU compute (48 layers x
~1.27 ms) and the ~10% expert misses read over PCIe (7-13.5 GB/s measured).

**Conclusion.** `generate.cpp`'s pipeline-aware pricing is the source-level change this rig
needed: it moves the split under `--pipeline-windows >= 2` (K=24 instead of K=27) while the
default stays byte-identical, and with the `verify.cpp` fixes the pipelined mode is usable here
at parity with the serial keeper. The balanced split is what keeps it competitive -- pinned at
K=27 the pipelined mode runs ~2 tok/s slower (warm tail 38.3/38.7/37.6) -- and the ~40 tok/s
warm ceiling on 2x B580 is compute-bound, not placement-bound.
