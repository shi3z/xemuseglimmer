# Round 10, Phase 1: inventory of every instructed item vs. what exists (cross-checked against reports #1-#9, commits and raw data)

Legend: **V** implemented and verified with data in the repo; **P** partial (what is missing is stated); **U** implemented but unverified; **N** not implemented.

## Multi-agent KV sharing (HOUSHO-style, Report #9 task P2)
| item | status | evidence / gap |
|---|---|---|
| Global KV sharing between sessions | V | `CellCache::seq_clone` shares cells through the per-cell owner bitset (`owners_`); 91-95% prefill reuse, `xe2_multi_agent/` |
| Agent-local sliding-window KV | V | layer-aware window table (`wowners_`), 39 sliding layers x 12288 slots; random test `xe2_kv_random/` |
| Hierarchical prefix sharing | P | prefix cache (LRU, N entries) + per-turn checkpoints give a chain, but there is no explicit tree/trie with per-node refcounts; only exact-prefix-longest-match |
| Copy-on-write | P | cells are never written after commit, so sharing is by ownership bit and new tokens go to private cells (functionally CoW); no block-level CoW of a partially filled shared block (not needed with per-token cells) |
| Single-flight prefill | P | done in the benchmark driver (seed request first); **not** inside the runtime: two simultaneous requests with the same new prefix would both prefill |
| Dynamic fork | P | `clone` op at session level works at any position <= end; no fork-at-generation-time API, no fork benchmark at 96K/128K |
| Reference counting | P | owner bitset (<=64 sequences) instead of counts; prefix checkpoint lifetimes by LRU, not refcount |
| Continuous batching | V | `-max_decode_sequences`, batched decode of N agents; scaling measured 1-32 |
| Memory-aware scheduling | N | slots are sized statically (`N*2800+4096`); an idle live session can be invalidated as window victim and then refuses its next step instead of re-prefilling (design limit documented in PHASE1_CORRECTNESS.md) |
| KV reclaim at agent end | V | `close` frees cells/window rows immediately (checked by the random test: no stale owner) |
| 1/2/4/8/16/32 agents, shared vs independent | V (1 run per point, 8K) | N=32 independent killed; no repeats; no GPU utilisation; no DFlash; 16K/32K/60K only at N=4 |
| 8 agents sharing sweep 0-90% | V (1 run) | |
| Physical vs logical concurrency | P | decode batch width recorded (`max_active`); no timeslicing study |
| GPU busy %, TTFT p50/95/99 | P | TTFT yes; GPU utilisation **not measured** |

## 96K / 128K (Report #8/#9 P3)
| item | status |
|---|---|
| closed-loop 96K (model chooses tools; 5 task types) | V: DFlash+KV 10/10, stock 5/5 (1-2 seeds only) |
| closed-loop 128K | V: DFlash+KV 8/8, stock 5/5; one unexplained 1800 s first-request stall (not reproduced) |
| 1000-turn soak | V at **60K only** (1020 turns, 0 errors); **N at 96K / 128K** |
| scripted replay vs. model-driven closed loop | the 60K soak is scripted replay; closed-loop is separate (needs to be stated in the soak report) |
| prefix restore / fork / DFlash rollback at 96K/128K | N (restore at 60K measured earlier) |
| retrieval / multi-fact at 96K, 128K | V in closed-loop (ctx_retrieve, ctx_combine); small n |
| appends at context end; >128K limits | N |

## KV correctness (Report #8/#9 P1)
| item | status |
|---|---|
| 1/116 short-set flip, max KL 0.017 explained | V (FP16 near-ties; flat-vs-flat chunk change flips the same rows) |
| 8192-slot base checkpoint loss | V (prefix-cache LRU; 8 entries fixes) |
| >=1000 randomized commit/rollback/fork/restore/ring-wrap tests, flat vs layer-aware on identical sequences | V (270,000 ops; **host-side CellCache model only**, not a GPU-attention run) |
| DFlash rollback check (was 14 rows) | V by text equality of 4x64 tokens (greedy); LOGIT_DUMP only keeps 5 rows in DFlash mode; **no sampled-distribution check** |
| stale references on physical slot reuse | V in the random test; rewind guard added |
| Unverified: window-table invalidation of idle live sessions under pressure (design limit, not fixed) | known defect |

## Other reported items
| item | status |
|---|---|
| OOM ladder: compute release, fault injection | V (9/9, greedy identical); real-OOM path not triggered |
| dynamic chunk/draft shrink, DFlash pause, plain fallback, host KV offload, runtime planner | **N** (planner rms 0.44 GiB, max 1.7 GiB, offline only) |
| sampling-distribution preservation after recovery | N |
| draft latency <= 8 ms | N (14.5-15.2 ms in-runner; 11-12 isolated; the gap is unexplained) |
| draft breakdown (GEMM/attn/norm/vocab/selector/softmax/alloc/copy/launch/sync) | P (unitrace of round 2 only: GEMM 5.9, sgemm 0.96, small kernels 1.9 ms) |
| cost-based copy selector | V negative (-9%) |
| W4A8 | V negative E2E, off |
| multi-agent intelligence | **invalid design**: single agent 92-97.5% (ceiling); conclusions limited to "no effect measurable at ceiling" |
| root README update | **N** (only docs/xe2.md) |
| unopened figures `multi_agent_context_size`, `kv_memory_breakdown_by_layer_type` | N (not opened) |
| main untouched; stable-merge candidates listed, not merged | the round-10 instruction now authorises merging *verified* items (Phase 7) |

Order of work this round: P2 (difficulty-calibrated suite, pilot first), P3 gaps (runtime single-flight, GPU utilisation, repeats), P4 draft decomposition on GPU, P5, P6, P7, P8.
