# Round 10 status matrix (one table per area: done / conditions / result / verified)
Common protocol (applies to every row; fixed before further runs): Muse-Glimmer-1.5-30B Q4_K native-int4, one Arc Pro B60 (`sycl:1`, 24 GB), official sampling T=1.0 / top-p 0.95 / top-k 64 unless "greedy" is stated, warm-up = one resident process (first request discarded where a figure says so), prefix cache as stated, DFlash = probabilistic draft n_draft 7. Speed and quality are reported separately. "Verified" = measured here with raw data in the repo AND a correctness check; "measured-1x" = one run per point.

| Area | Method / item | Status | Conditions | Result | Verified? | Main candidate? |
|---|---|---|---|---|---|---|
| Long context | 60K soak | done | 1020 turns, scripted replay, DFlash | 0 errors, p50 4.1 s, VRAM 21.4 GiB flat | yes (measured-1x) | n/a (test) |
| Long context | 96K soak | done | 1020 turns, scripted replay | 0 errors, p50 4.5 s, 22.9 GiB flat | yes (measured-1x) | n/a |
| Long context | 128K soak | done | 1020 turns, scripted replay | 0 errors, p50 5.1 s, 23.5 GiB flat | yes (measured-1x) | n/a |
| Long context | model-driven 1000-turn soak, >128K, fault during soak | NOT done | - | - | no | - |
| KV sharing | PrefixBroker single-flight (wrapper) | done | cold burst, 8K shared + 0.5K unique, 1-32 agents | 8 agents 215 -> 31 s; 4x60K 1191 -> 157 s | measured-1x, no repeats; GPU util not measured | tooling only (bench dir), not engine |
| KV sharing | runtime single-flight gate (patch 0020, default-off) | done (experimental branch only) | 8 agents 8K shared; hierarchical 12 agents; owner cancel/timeout, greedy | 215→30.7 s; 378→37.7 s (4 capture slots); ownership transfer 3/3; 1 near-tie follower differs (logits not checked) | measured-1x, no repeats; GPU util not measured | no (not regression-verified for main) |
| KV sharing | per-block refcount/CoW, VRAM-aware admission, dynamic fork, host reclaim, owner-OOM/post-publication/fork-failure tests | NOT done | design in `docs/DESIGN_kv_sharing_runtime_vs_broker.md` | - | no | - |
| KV sharing | layer-aware KV (opt-in patch set 0018) + rewind guard | done; regression run 2026-12-28 | targeted guard test baseline vs candidate; 11.7M-check randomized campaign; E2E greedy | guard: baseline accepts 3/3 over-margin rewinds and corrupts (24 violations), candidate refuses 3/3, 0 violations; campaign 0 violations; E2E plain-flat vs ring differs on one near-tie prompt (numerical, open question) | yes | **merged to main (patch files, opt-in, inert unless KV_WIN_SLOTS)** |
| Draft latency | decomposition on device timeline | done | 3.7K ctx, n_draft 7 | 10.8 ms/draft: GEMM 5.9, attention 2.6, rest 2.3 | yes (unitrace) | n/a |
| Draft latency | 8-9 ms verify host tail | open | 59 ms host vs 50 ms device | cause not found; queue-cleanup hypothesis rejected | - | - |
| Draft latency | 8 ms target | NOT reached | - | weight-read floor ~5 ms; needs 2 big rewrites (~1 ms each) | - | - |
| Draft latency | env/runtime variants (L0 v2, immediate cmdlists, SYCL graph, event sync) | done, none adopted | forward ms x3 | no gain (graph worse) | yes | no |
| OOM recovery | ladder incl. compute-buffer release, greedy fault injection | done; regression run 2026-12-28 | fault-free vs KV_FAULT_GROW=2/4 (plain) and 3 (DFlash), greedy | ladder events 2/4/3, text byte-identical in 3/3 (earlier 9/9) | yes | **merged to main (patch files, inert unless fault/pressure)** |
| OOM recovery | sampled-distribution preservation | inconclusive | same-seed runs not byte-reproducible | cannot be judged by byte equality | NO | not claimed |
| OOM recovery | dynamic draft shrink, DFlash pause, host KV offload, runtime planner, multi-agent pressure | NOT done | - | - | no | - |
| Intelligence | hard multi-agent suite | pilot done | 24 problems x 2 seeds, single acc 46% | debate/hier 75%, tree 69%, parallel 67% (2-4x tokens) | partly (n small, p uncorrected) | n/a (research) |
| Intelligence | >=100 problems, >=3 seeds, equal-token single baseline | NOT done | - | - | no | - |

## Main-integration scope (Phase 7) - only items verified above (DONE for items 1-3, see `docs/data/xe2_regression_r10/README.md`)
1. rewind guard (cell_cache) - regression test first
2. compute-buffer release rung of the OOM ladder - regression test first
3. `-prefix_cache_entries 8` config - regression test first
Stay default-off / not merged: layer-aware KV as default, W4A8, cost-based copy selector, SYCL graph, the GGML_SYCL_SYNC_MODE experiment, PrefixBroker is present only as a benchmark helper (`packaging/xpu/bench/agent_broker.py`, used by pfx_regress.py), not as engine code.

## Failure classification rule for the regression run (both baseline main and candidate)
For each failing case record: arm (baseline / candidate), phase, and class = environment (OOM from other process, driver/L0 error, rate limit, disk) vs implementation (output differs from baseline, hang, crash reproducible). Environment failures are rerun once; implementation failures block the merge.

3. `-prefix_cache_entries 8`: greedy text identical with cache 0 and 8; second/third request reuse 5,620 of ~6.2K prompt tokens (config guidance, no code). Verified 2026-12-28.
