# Multi-agent KV sharing: PrefixBroker (Round 10, Phase 3)
Gap found in the inventory: the worker's prefix cache only helps *after* a checkpoint exists. When N agents arrive **at the same moment** with a common prefix (cold burst), every agent prefills its own copy (no runtime-level single-flight).
`packaging/xpu/bench/agent_broker.py` adds, above the unchanged worker (JSONL protocol): **single-flight prefill** (one seed request prefills the common prefix, followers wait for the checkpoint), a **hierarchical prefix registry** (longest registered prefix wins; child prefixes extend parents), **lease refcounts** per prefix + `release_idle`, **memory-aware admission** (at most `max_active` requests run; the rest queue FIFO = logical concurrency above physical), and **dynamic fork** (`fork(parent_prompt, suffix)` reuses the registered parent).
Benchmark `broker_bench.py`: N agents, 8,000 shared + 500 unique tokens, 48 new tokens, official sampling, one B60, no checkpoint beforehand. Raw rows: `broker.jsonl` (1 run per point; no repeats yet).

| agents | wall: no broker -> broker | prefilled tokens: no broker -> broker | TTFT p95 |
|---|---|---|---|
| 1 | 19 -> 19 s | 8,041 -> 8,041 | 16.1 -> 16.2 s |
| 2 | 37 -> 21 s | 16,086 -> 8,637 | 33 -> 17 s |
| 4 | 81 -> 23 s | 32,071 -> 9,722 | 77 -> 20 s |
| 8 | 215 -> 31 s (7.0x) | 64,021 -> 11,872 | 209 -> 26 s |
| 16 (max 8 active) | 273 -> 46 s | 68,426 -> 16,277 | 267 -> 42 s |
| 32 (max 8 active) | 346 -> 84 s | 76,370 -> 24,221 | 336 -> 77 s |
| 4 x 60K shared | 1191 -> 157 s (7.6x) | 247,627 -> 63,611 | 1184 -> 154 s |

* Without the broker a burst behaves exactly like independent sessions (8 agents: identical 64,021 prefilled tokens, 215 s) - the existing prefix cache gives no help to simultaneous arrivals.
* With the broker the prefix is prefilled once (8,000 + N x ~500 unique tokens), so cost grows with the *unique* part only. Remaining growth with N comes from the unique prefill (~560 tok/s) and from decode.
* Peak VRAM (figure `multi_agent_kv_memory_scaling_broker`): 16.3 GiB (1 agent) -> 18.2 (8) -> 19.7 (32) with the broker vs 19.5 (8) / 21.2 (16) without; the 16->32 dip is a configuration effect (window-slot sizing `N*2800+4096`, admission cap 8), not a trend. GPU utilisation was **not measured** (no xpu-smi); aggregate speed numbers are wall-clock.
* Still open: runtime-integrated (not wrapper) single-flight, true per-block refcounts / copy-on-write in the cache (the cache still uses an owner bitset), memory-aware scheduling by VRAM headroom instead of a fixed `max_active`, KV reclaim of idle sessions to host.
Figures: `docs/img/xe2_bline/multi_agent_throughput_scaling_broker`, `multi_agent_kv_memory_scaling_broker` (PNG+SVG). Repro: `broker_bench.py /data/xe2work out.jsonl NAME N 8000 500 MODE=naive|single_flight|independent [MAXACT=8]`; plots `packaging/xpu/broker_plots.py`.
