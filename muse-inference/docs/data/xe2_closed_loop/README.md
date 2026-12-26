# Phase 9: closed-loop agent benchmark (`packaging/xpu/bench/closed_loop.py`, `cl_analyze.py`, `glimmer_chat.py`)
The model itself decides and issues tool calls (native `<atem:invoke>` format, prompts rendered with the official `chat_template.jinja`, reasoning strength "medium"); the driver executes the tool in a sandbox, appends the result and the next prompt is written only after the previous answer (runner `MUSE_LIST_GATE`). Success is checked on sandbox files (tests pass / JSON equals target / answer correct), not on text. Official sampling (temp 1.0, top-p 0.95, top-k 64), never greedy. Tasks: bugfix, json_edit, refactor (3 files), doc_qa (needle in the reference), tool_out. 3 seeds x 5 tasks = 15 episodes per configuration, one B60, 8K and 60K-token reference context, `MUSE_LIST_RETRY=2`.

| ctx | config | success | valid calls | episode median / mean s | turn p50 / p95 / p99 s | decode tok/s | ms per generated token | peak GiB |
|---|---|---|---|---|---|---|---|---|
| 8K | plain decode | 15/15 | 100% | 26.1 / 26.1 | 3.44 / 6.77 / 7.20 | 21.8 | 56.4 | 16.7 |
| 8K | DFlash (prob.), flat KV | 15/15 | 99% | 9.3 / 12.0 | 1.22 / 1.93 / 2.38 | 82.0 | 23.9 | 19.8 |
| 8K | + layer-aware KV (auto) | 15/15 | 100% | 9.9 / 11.5 | 1.25 / 2.22 / 4.52 | 76.6 | 23.5 | 20.1 |
| 8K | + W4A8 prefill | 15/15 | 99% | 9.4 / 10.7 | 1.10 / 2.12 / 2.65 | 76.9 | 22.4 | 20.1 |
| 8K | + copy lookup | 15/15 | 100% | 10.2 / 11.0 | 1.22 / 2.10 / 2.34 | 74.9 | 22.0 | 20.1 |
| 60K | plain decode | 15/15 | 100% | 43.5 / 52.1 | 5.70 / 10.05 / 11.37 | 13.7 | 101.8 | 22.1 |
| 60K | DFlash (prob.), flat KV | 15/15 | 100% | 18.8 / 28.4 | 2.44 / 4.65 / 5.62 | 35.8 | 59.8 | 23.3 |
| 60K | + layer-aware KV (auto) | 15/15 | 100% | 13.5 / 22.5 | 1.50 / 2.95 / 4.17 | 60.8 | 46.0 | 21.4 |
| 60K | + W4A8 prefill | 15/15 | 100% | 12.4 / 21.3 | 1.51 / 2.79 / 3.75 | 61.0 | 44.3 | 21.4 |
| 60K | + copy lookup (ctx12) | 15/15 | 100% | 12.4 / 21.5 | 1.51 / 2.90 / 3.67 | 58.0 | 43.4 | 21.4 |

* 60K plain -> best: episode median 43.5 s -> 12.4 s (3.5x), turn p50 5.7 -> 1.5 s; with identical task success. 8K: 26.1 -> ~9.4 s (2.8x).
* Layer-aware KV matters at 60K (episode median 18.8 -> 13.5 s, decode 35.8 -> 60.8 tok/s, peak 23.3 -> 21.4 GiB), is neutral at 8K (within noise; it also costs +0.3 GiB there).
* W4A8 and copy lookup: within run-to-run noise end to end (W4A8 only helps prefill, ~0.55 -> 0.40 s p50 incremental prefill at 60K); copy lookup gives no gain in this workload (fixed rule; the cost-based `DFLASH_COPY_AUTO` selector was not evaluated).
* Generated tokens per episode differ by config (462-512 mean) because sampling is stochastic; `ms per generated token` separates this effect from engine speed. The mean is above the median because seed 0 of the first task (bugfix) of each configuration includes the one-off cold start (model load/first prefill of the 8K/60K reference).
* TTFT here = incremental prefill of the new turn (p50 0.4-0.6 s at 60K, p95 <= 0.9 s); the first-turn prefill is not in the percentiles.
* OOM recoveries: 0 in all 150 episodes (no retries used). KV correctness is covered by the Phase-2 tables, not re-measured per episode.
* Not done: 96K/128K closed loop, subagent-parallel research task, long-document multi-file tasks beyond doc_qa, more seeds. Single machine, one run per (config, task, seed).
Raw: `cl.jsonl`, `summary.json`. Figures: `docs/img/xe2_bline/agent_task_completion_time`, `agent_task_success_rate`.
