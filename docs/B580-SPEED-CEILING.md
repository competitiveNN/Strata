# Strata speed ceiling on 2x Arc B580 (12 GB each)

## Hardware reality (verified 2026-10-13)
- 2x `8086:e20b` Intel Arc B580, **12 GB each** (xpu-smi: 12216 MiB), 200W cap. NOT B60.
- The 60 tok/s reference in `docs/INTEL_ARC.md:22` is **2x Arc Pro B60 24 GB** (48 GB total, `8086:e211`), with **100% of experts resident** in VRAM on both cards. That is a different machine with more VRAM AND more compute.

## Model
- Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO IQ3_XXS, 36 layers, 24576 MoE experts (128/layer), ~40 GB pack.
- B580 holds ~26% of experts in VRAM (2023/24576 slots ≈ 3.32 GiB cache on 1 GPU). The 2x B60 held ~48 GB → 58-61 tok/s.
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