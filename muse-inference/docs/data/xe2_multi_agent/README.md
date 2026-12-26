# Phase 2 (round 9): multi-agent KV sharing on one B60

## What was built (and what was only investigated)
HOUSHO (`github.com/shi3z/housho`) is a separate CUDA engine and scheduler (A100); its code is not portable, its ideas are: paged/ring K/V with copy-on-write forks, prefix snapshots, single-flight prefix wait (3.13, default off there), host-RAM tier, continuous batching with chunked prefill. The ExecuTorch ggml-SYCL engine already contains the mechanisms and this round measures them instead of re-implementing them:
* **Global-KV sharing between agents + CoW**: `CellCache::seq_clone` gives the fork's sequence ownership bits on the same global cells (no copy); each agent's own appended tokens take new cells. Sliding-layer rows are claimed per token from the window table, so the **agent-local sliding KV** is `slots x 39 KiB` (allocated up front by `KV_WIN_SLOTS`; here `N x 2800 + 4096` slots), and the shared part exists once.
* **Hierarchical prefix sharing / checkpoint refcount / immediate reclamation**: the prefix cache keeps snapshots (sequences holding the prefix) that forks clone from; a snapshot's cells are freed when its sequence is removed (`seq_rm`: cells with no remaining owner are freed at once, `drop_from`). Window rows of idle sequences are reclaimed under pressure (LRU victim, Phase 1).
* **Single-flight prefill**: *not* implemented inside the engine (concurrent identical prefills are not de-duplicated by the runtime). The driver does it: one seed request prefills the shared prefix (its prompt-end checkpoint is the snapshot) before the agents fork. Without it N simultaneous agents would each prefill the common prefix (`independent` rows are the lower bound of that waste). A runtime-level single-flight wait (as HOUSHO's) remains to do.
* **Continuous batching**: the multiplexed worker's decode batch (`-max_decode_sequences`) batches the agents' decode steps.
* **Memory-budget dynamic scheduling**: only static sizing so far (slots rule from Phase 1; the planner is offline). No runtime admission control by memory yet.
* **Not implemented**: host-RAM KV eviction/time-slicing of sessions (not needed up to 32 agents x 8K, or 4 x 60K, in 24 GB with sharing), dynamic agent fork API beyond prefix-cache clone, DFlash in the multi-agent runs (plain decode only).

## Setup (`packaging/xpu/bench/multi_agent_bench.py`)
Worker (`muse_glimmer_batching_worker`, JSONL protocol), plain decode, official sampling (temp 1.0, top-p 0.95, top-k 64), each agent = own session, context = shared part (identical for all agents) + agent-unique part, then 3 turns (64 new tokens, then a ~700-char tool-result chunk appended). `shared`: prefix cache on + seed prefill of the shared part (included in wall time); `independent`: prefix cache off. One run per point (no repeats; times include everything). Raw: `ma_raw.jsonl`, summary `summary.json`, analysis `bench/ma_analyze.py`.

## Results
**Agent scaling (8K context, 90% shared)** - end-to-end, i.e. prefill included, so the numbers measure the whole agent workload, not isolated decode:

| agents | shared wall s | independent wall s | shared agg tok/s | indep agg tok/s | shared peak GiB | indep peak GiB | prefilled tokens shared / indep | reuse % shared / indep |
|---|---|---|---|---|---|---|---|---|
| 1 | 27.2 | 27.0 | 7.1 | 7.1 | 16.36 | 16.36 | 8.0K / 8.0K | 95 / 66 |
| 2 | 30.6 | 77.5 | 12.5 | 5.0 | 16.47 | 16.93 | 9.2K / 31.4K | 95 / 33 |
| 4 | 37.7 | 112.9 | 20.4 | 6.8 | 16.68 | 17.71 | 11.7K / 39.7K | 95 / 58 |
| 8 | 57.9 | 387.9 | 26.5 | 3.7 | 18.31 | 19.27 | 16.6K / 102K | 95 / 45 |
| 16 | 162.0 | 987.6 | 18.6 | 3.1 | 20.67 | 23.07 | 42K / 174K | 91 / 54 |
| 32 | 421.2 | >2990 (killed at 50 min, 23 requests failed) | 14.2 | <1.4 | 20.44 | 22.51 (at kill) | 77K / >271K | 91 / 48 |
Sharing makes the workload 2.5x (4 agents) to 6.1x (16 agents) faster and at 32 agents the only runnable option (independent sessions did not finish). Aggregate throughput peaks at 8 agents (26.5 tok/s vs 7.1 for one agent = 3.7x) and then falls because each agent's unique tail and appended tool results are still prefilled serially (prefill is ~560 tok/s on this engine) - the scaling limit here is prefill, not decode or VRAM (shared peak stays < 20.7 GiB up to 32 agents).
**Per-agent throughput** (agg / N): 7.1 / 6.3 / 5.1 / 3.3 / 1.2 / 0.44 tok/s for 1/2/4/8/16/32 agents (shared). **Concurrent active agents** = N (all sessions resident). **TTFT** p50/p95/p99 at N=8 shared: 1.27/12.7/14.3 s; N=32: 9.8/101/121 s (queueing behind other agents' prefill); independent N=8: 35/190/194 s.
**Memory split** (exact K/V sizes; allocations, not measured per category): local sliding KV = slots x 39 KiB = 0.26 / 0.36 / 0.57 / 0.99 / 1.8 / 3.5 GiB for 1/2/4/8/16/32 agents; global KV (13 KiB/row, upper-bound estimate with ~900 tokens appended per turn) shared 0.13 / 0.18 / 0.26 / 0.43 / 0.78 / 1.47 GiB vs independent 0.13 / 0.26 / 0.53 / 1.06 / 2.1 / 4.2 GiB. The measured peak difference at 16 agents (2.4 GiB) is larger than the global-KV difference (1.3 GiB) because independent sessions also hold their larger prefill working set concurrently. Scheduling overhead was not measured separately.
**Sharing ratio (8 agents, 8K):** shared aggregate 5.0 / 5.8 / 10.4 / 10.7 / 19.2 tok/s at 0 / 25 / 50 / 75 / 90 % vs independent 3.3 / 3.4 / 4.4 / 3.8 / 3.7; peak VRAM shared 19.6 -> 18.4 GiB. At 0% sharing the "shared" mode still gains (5.0 vs 3.3) from checkpoint reuse of each agent's own history.
**Context size (4 agents, 90% shared):** wall 63.8 / 119.7 / 242.5 s (shared) vs 304.8 / 703.3 / 2567 s (independent) for 16K / 32K / 60K common context (4.8x / 5.9x / 10.6x); peak 17.6 / 18.1 / 18.9 GiB vs 18.5 / 20.4 / 22.9 GiB.
Figures: `multi_agent_throughput_scaling`, `shared_vs_independent_kv_memory`, `context_sharing_ratio_vs_throughput`, `multi_agent_context_size` (`docs/img/xe2_bline/`).

## Caveats / limits found
* Single runs, no repeats; generated-token counts are fixed (64/turn) so tokens/s is not confounded by answer length, but sampling still varies the text.
* Idle resident sessions can be invalidated as window-table victims when slots are too few (Phase-1 finding): the driver sizes slots = N x 2800 + 4096 so this did not occur (0 errors in all shared runs).
* The aggregate-throughput curve measures the prefill-dominated agent workload; an isolated decode-batching curve (many agents, long generation) was not measured in this round.
* Independent N=32 and 4x60K independent ran at 22.5-22.9 GiB (near the limit); the 4x60K independent case took 2567 s.
