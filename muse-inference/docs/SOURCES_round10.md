# Round 10: where each headline number comes from

Every figure in `STATUS_MATRIX_round10.md` and the Round 10 report maps to a raw-data directory under `docs/data/`. Statuses (verified / measured-1x) are in the matrix; this file only gives provenance. Paths are relative to `docs/data/`.

| Headline number | Source (raw data + README with the reproduction command) |
|---|---|
| 60K / 96K / 128K soak: 1020 turns, 0 errors, p50 4.1 / 4.5 / 5.1 s, VRAM 21.4 / 22.9 / 23.5 GiB | `xe2_soak1k/soak1k.jsonl` (60K); `xe2_soak_96k_128k/soak96.jsonl`, `soak128.jsonl`. Scripted replay, not model-driven. |
| Closed loop (model chooses tools) | `xe2_closed_loop/cl*.jsonl`, `summary.json`, `summary_long.json` |
| PrefixBroker single-flight: 8 agents 215 -> 31 s; 4x60K 1191 -> 157 s | `xe2_kv_sharing_broker/broker.jsonl` (+ README) |
| Runtime single-flight gate (patch 0020): 215 -> 30.7 s; hier 378 -> 37.7 s; cancel/timeout | `xe2_runtime_single_flight/` (`sf_native.jsonl`, `hier.jsonl`, `cancel_events.txt`, `sf_robust*.json`). Experimental branch only. |
| Layer-aware KV: guard test, 11.7M-check campaign, E2E greedy | `xe2_regression_r10/` (`kv_random_baseline_noguard.txt`, `kv_random_candidate_guard.txt`, `e2e_*_summary.txt`, `nearTie_logits_req3.txt`, `reg7.sh`); earlier work in `xe2_layer_kv/`, `xe2_kv_random/` |
| Prefix cache 8 entries: greedy identical, 5,620 of ~6.2K tokens reused | `xe2_regression_r10/pfx_regress.json` |
| OOM ladder: events 2/4/3, text byte-identical 3/3 | `xe2_oom_ladder/` (`fi*.ladder.log`, `fi*.out`); `xe2_oom_recovery/` for the earlier 9/9 |
| Draft latency 10.8 ms: GEMM 5.9, attention 2.6, rest 2.3 | `xe2_draft_latency/` (`phase_*.txt`, `r10/`); README has the unitrace command |
| Env/runtime variants (L0 v2, immediate cmdlists, SYCL graph, event sync): no gain | `xe2_draft_latency/env_variants_decode_tok_s.txt` |
| Hard multi-agent pilot: single 46%, debate/hier 75%, tree 69%, parallel 67% (24 problems x 2 seeds) | `xe2_multi_agent/hard_final_seed1.jsonl`, `hard_final_seed2.jsonl`, `hard_s12_table.md`, `INTELLIGENCE_HARD.md`. The 100-problem set is `mh_problems_r11_100.json`. |
| Earlier ceiling result (single 92-97.5%): invalid design | `xe2_multi_agent/INTELLIGENCE.md`, `intel_low/medium.*` |
| Non-adopted experiments: W4A8, mixed precision, copy selector, hybrid | `xe2_w4a8*/`, `xe2_mixed_precision/`, `xe2_copy_auto/`, `xe2_copy_lookup/`, `xe2_hybrid/` |
| Full item-by-item status and gaps | `docs/INVENTORY_round10.md`, `docs/STATUS_MATRIX_round10.md` |

Not yet backed by a raw-data directory in the repo: the Round 11 100-problem sweep (it lives in `/data/xe2work/r3/mh11_s1.jsonl` until the run ends and is copied in).
