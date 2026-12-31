# Round 11 fixed protocols (written 2026-12-31; fields marked TBD are not yet fixed and must be fixed before the run)

## A. Multi-agent intelligence (Phase 1)
- Problems: `docs/data/xe2_multi_agent/mh_problems_r11_100.json` (100 problems, 3 labelled difficulty levels 31/41/28; labels are NOT monotone with measured accuracy, so strata use the per-problem single-agent accuracy). Grading: fixed per-category checkers in `packaging/xpu/bench/ma_hard.py`; no change between seeds.
- Model/engine: Muse-Glimmer-1.5-30B Q4_K native-int4, `sycl:1`, `-max_decode_sequences 8`, problem concurrency PAR (see `par` in each row), official sampling T=1.0 / top-p 0.95 / top-k 64. wall_s is measured under concurrency, not an isolated latency.
- 13 methods, token caps and orders: `/data/xe2work/r3/mh11_chain.sh` (copy in repo TBD). Seeds 1, 2, 3 (`SEED=n`); unit of analysis = problem; cluster bootstrap 10k, Holm over method-vs-single tests (`packaging/xpu/mh11_analysis.py`).
- Seed-to-seed variability is reported from per-problem agreement (seed1 vs seed2: single 0.82, debate 0.81).

## B. Draft latency experiments (Phase 5)
Fixed (from `data/xe2_draft_latency/README.md`): probabilistic DFlash n_draft 7, `SPEC_TIMING=1` per-cycle phase lines, context 3.7K (also 8K/60K/128K for the context-independence check), official sampling, same binary, same model, no other GPU job.
Per run: warm-up = first request discarded; N cycles per rep TBD (>= 200); reps >= 5 each arm, **interleaved A/B/A/B** (baseline, candidate alternating) to cancel drift.
Metrics: median propose ms (phase line), spread (min/max across reps), decode tok/s as secondary.
Decision rule: a candidate counts as faster only if the median propose-time improvement exceeds the between-rep spread of the baseline in BOTH halves of the interleaved sequence, and is re-measured in a second interleaved session. Reference noise scale for approximations: max|Δlogit| mean 0.23, max 0.30 (professor's figure from the approximate-branch study; not re-measured here).
Experiments, one at a time, each with its own baseline pairing:
1. pinned (host-pinned) buffer for the 448-byte proposal readback. Correctness: greedy output identical to baseline.
2. only if 1 is confirmed: GPU-side top-k/top-p as a separate condition. Report speed AND output agreement (greedy token match rate and the sampled-distribution check cannot be judged by bytes; use logit/KL on fixed prompts).
Status: neither experiment has been run yet.

## B'. Finding before running experiment B.1 (2026-12-31, code reading only, no measurement)
`GgmlExecutor::output_staging()` (`backends/native/runtime/engine/ggml/GgmlExecutor.cpp`, ~line 3792) already copies executor outputs device->host into a buffer from `ggml_backend_dev_host_buffer_type`; for SYCL that is `ggml_backend_sycl_host_malloc` (host-pinned USM). So the executor's output readback is ALREADY pinned and reused across calls. A new "pinned buffer" would therefore change nothing on this path. Not yet checked: whether the draft proposal's 448-byte readback goes through this path or through a separate pageable copy in `extension/llm/batching/speculative/speculative_executor.cpp`. B.1 is run only if that check finds a pageable path; otherwise it is recorded as "already in place / no-op" with no speed claim.

## C. "Faster" versus "smarter" (multi-agent), recorded criteria
- Difficulty design: 100 problems, labels 0/1/2 (31/41/28) are NOT monotone with measured accuracy (0.45/0.32/0.61), so strata use per-problem single-agent accuracy over seeds (never / sometimes / always solved). Seed 1+2: 47% never, 18% sometimes, 35% always.
- Smarter = final accuracy above the **token-matched single-agent baseline** (extended / extended_hi / repeat) with a paired cluster-bootstrap CI that excludes 0 after Holm correction. Faster = same accuracy at fewer generated tokens or less GPU-work proxy (prefill x0.1 + generated; an estimate, not measured GPU time). wall_s is under concurrency and is not used for either claim.
- Seed 1+2 result: collaborative methods beat `single` by +18 to +28 pt, but hier (0.715) vs `extended_hi` (0.685) differs by 3 pt, inside the CI; so the supported statement is "more thinking tokens helps", not "collaboration is smarter". `reflect` is the efficiency winner (0.64 at ~3.5K tokens). `parallel` and `bestofn` are worse than token-matched single.
- Suspicion checks: seed agreement per problem (single 0.82), grading fixed across seeds, a per-problem breakdown after seed 3 to look for gains concentrated in a few problems.
