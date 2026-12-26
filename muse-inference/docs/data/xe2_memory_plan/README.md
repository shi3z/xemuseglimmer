# Phase 1-3: layer-aware KV stabilisation, KV correctness, memory planner (branch experimental-bline-port)

## Phase 1 - why 4096 window slots failed, and why 4096 peaks higher than 16384
* Root cause: `claim_window_slots` invalidated every idle checkpoint first and never re-ran eviction. Rows kept alive only by the invalidated checkpoints were never reclaimed, so a 508-slot step was refused with 3,615 of 4,096 rows "in use" although re-eviction freed them (3615 -> 2176). Fix: after each invalidated victim, run `evict_window_slots()` and re-check, one victim at a time (patch 0018).
* Victim policy changed from lowest `max_pos` (always the shared base checkpoint) to LRU (`last_use_`).
* Capacity rule (measured, 60K DFlash, 2 episodes x 6 turns): live session needs ~ window + margin + chunk = 2688 slots; every retained restorable checkpoint needs up to another window (2048) of distinct rows. With <= 4096 slots no checkpoint survives, each episode re-prefills the 61K base (~150 s) and a second full 61K context's global K/V is resident, which is why 4096 peaks higher (22.1-22.2 GiB) than 16384 (21.8 GiB). 5120 slots: 20.76 GiB, 22.9 s/episode (best); 6144/12288/16384 work; **8192 still loses the base checkpoint (177.9 s, 22.6 GiB) - not root-caused** (diagnostic traces `[clone_refuse]`, `[win_invalidate]` are compiled in; not yet run).
* Figure: `docs/img/xe2_bline/sliding_window_slot_utilization`. Data: `docs/data/xe2_layer_kv/stability/`.

## Phase 2 - KV correctness (flat = reference, forced identical prompts, greedy, prefix restore/fork/eviction)
| test | rows | mean KL | max KL | top-1 | logit RMSE mean/max |
|---|---|---|---|---|---|
| ring 12288 vs flat (13-prompt 60K chain) | 60 | 7.8e-5 | 0.0020 | 100% | 0.128/1.10 |
| ring 4096 vs flat (incl. forced re-prefill) | 60 | 8.6e-5 | 0.0016 | 100% | 0.130/1.07 |
| noise floor: flat chunk256 vs flat chunk512 | 60 | 7.8e-5 | 0.0023 | 100% | 0.116/1.35 |
| greedy DFlash + chain, ring 12288 | 14 | 3.2e-5 | 0.00036 | 100% | 0.066/0.56 |
| short contexts 4K-32K, 24 tokens, ring 4096 / 2816 | 116 | 3.1e-4 | 0.0178 | **99.14% (1 flip)** | 0.054/0.59 |
Ring-vs-flat equals the flat-vs-flat FP16 noise floor on the long chain. **Open:** the single top-1 flip (max KL 0.017) on the short set is not attributed (same for 4096 and 2816 slots; the short-set noise-floor run was not done). The DFlash rollback test has only 14 rows (weak). Not covered: window-boundary-specific tests beyond the chain, 120+ turn exactness, multi-session fork.

## Phase 3 - memory planner (`packaging/xpu/mem_planner.py`, `mem_model.json`, `memprobe.jsonl`)
Per-category probes (`MEM_PLAN=1`): compute buffers (target 486 MiB @chunk512, 894 MiB @2048; draft 78 MiB), K/V (exact: 13 KiB/row global + 39 KiB/slot sliding, draft 20 KiB), resident base ~18.4 GiB. The 12288-slot table costs +0.64 GiB at small context.
Fitted model: `peak = c0 + c_draft*[DFlash] + k_compute*compute + k_rows*rows/1000 + KV` with c0=16416, c_draft=2243, k_compute=1.43, k_rows=10.0 (MiB; n=25). **Leave-one-out error: rms 443 MiB, max 1695 MiB (flat 64K plain)** - the model is coarse (+-0.5 GiB), not a replacement for a safety margin on its own. Not done: graph cache/allocator reservation/driver overhead measured separately; the planner is offline (Python), not yet wired into startup auto-selection beyond `KV_WIN_SLOTS=auto`/`KV_PREALLOC=auto`.
The "maximum context" figure extrapolates this model (flat DFlash 56K, layer-aware DFlash 169K, plain 283K at 24,000 MiB); extrapolation beyond 128K is **estimated, not measured**. Largest verified: 128K layer-aware DFlash at 23.0 GiB.
