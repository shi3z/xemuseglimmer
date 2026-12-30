# Design: KV sharing — runtime responsibilities vs PrefixBroker (written Round 11, 2026-12-28)

Honest note on ordering: the first runtime piece (patch 0020, single-flight gate) was implemented *before* this document. The document fixes the boundary for the remaining items; nothing below that is marked "NOT done" exists yet.

## 1. Boundary
| Concern | Owner | Why |
|---|---|---|
| Which agents share which prefix (group/hierarchy semantics, "this is the document root") | **PrefixBroker / agent framework** (`bench/agent_broker.py`, bench dir only) | Only the application knows the task tree. The runtime sees token ids only. |
| Ordering/hinting: send owner first, fork children after, choose group sizes | PrefixBroker | Optional optimisation; correctness never depends on it. |
| Detecting a common prefix between concurrent requests, parking duplicates, releasing on publication | **Runtime** (`serving_runtime.cpp`, patch 0020) | Needs the real cache state (what is published/in-flight) and cancel/timeout/OOM events; a wrapper cannot see these without races. |
| Ownership transfer when an owner is cancelled/fails; timeouts | Runtime | Same: depends on request lifecycle. |
| Prefix checkpoint capture lanes (`-prefix_capture_slots`) | Runtime (config) | VRAM-bound resource. |
| Block ownership/refcount, copy-on-write, reclaim on cancel | Runtime/CellCache | Memory safety must not depend on callers. |
| VRAM-aware admission (how many sessions/forks fit) | Runtime | Needs live VRAM/OOM ladder state. |
| Per-agent budgets, stop/fork policy (adaptive intelligence) | Framework | Task semantics. |

Rule: the runtime must be *correct without a broker* (a request with a shared prefix is still served, just without the wait), and the broker must be *correct without the runtime feature* (it falls back to client-side serialisation, as in Round 10). The broker may pass a hint only through ordinary request fields; no private side channel.

## 2. Status (single source: STATUS_MATRIX_round10.md)
| Item | State |
|---|---|
| single-flight gate, ownership transfer, timeout | implemented, default-off, branch `experimental-bline-port`, 1-run measurements, 8 agents 215→30.7 s, hierarchical 12 agents 378→37.7 s |
| owner cancel / timeout tests | done (greedy; 1 near-tie follower differs, not verified with logits) |
| owner OOM during prefill, owner failure after publication, fork failure | NOT tested |
| block refcount / CoW | NOT done. Current design is an owner bitset in the layer-aware window table; refcounts are required only if two live sessions may *write* the same block, which the present append-only prefix checkpoints avoid. Decide with a test before building. |
| VRAM-aware admission | NOT done |
| dynamic fork API (fork a live session mid-decode) | NOT done; today a fork = new request with the parent's prompt hitting the prefix cache |
| agent-local sliding KV | layer-aware layout exists (opt-in, patch 0018); not tied to forks |
| host KV offload | NOT done |

## 3. Failure invariants to test (each as an injected-fault test)
1. Owner cancelled before publication → exactly one waiter becomes owner; others complete (done).
2. Owner times out → waiters proceed alone (done).
3. Owner OOM in prefill → OOM ladder runs, owner either completes or fails; waiters never hang beyond timeout.
4. Owner fails after publication → published checkpoint stays valid for waiters already released.
5. Waiter cancelled while parked → no leak, no wake-up of others.
6. After every scenario: VRAM returns to baseline, session table empty, greedy output equals feature-off output (near-tie divergences reported separately, with logits).

## 4. Measurement protocol
Cold cache each run, same prompts, `-prefix_capture_slots` ≥ concurrent owners, report prefilled tokens vs ideal, wall time, peak VRAM, ≥3 repeats before any claim (current numbers are 1 run).

## Consistency with the existing prefix cache (`-prefix_cache_entries 8`) and the PrefixBroker role (added 2026-12-30)
- **Existing reuse is sequential and exact-prefix.** With 8 entries, the 2nd/3rd request of the same ~6.2K-token prompt reuse 5,620 prompt tokens (`data/xe2_regression_r10/pfx_regress.json`; greedy text identical with cache 0 and 8). This path needs a *finished* earlier request: it publishes a checkpoint, later requests restore it.
- **What single-flight adds is the concurrent case.** Without it, N simultaneous requests with the same new prefix all miss the cache and all prefill (215 s for 8 agents at 8K). The gate (patch 0020) makes the first request the owner and holds followers until the owner publishes its checkpoint; followers then take the same restore path as the sequential case. So followers' reuse is bounded by the same checkpoint granularity (5,620 of ~6.2K in the config above), not by anything new in the gate. The gate does not change what a checkpoint contains.
- **Capacity coupling:** each live owner holds a capture slot, so `-prefix_capture_slots` must be >= concurrent owners (hier 12 agents needed 4 slots); with 8 cache entries an LRU eviction between owner publish and follower restore is the known failure mode (8192-slot base checkpoint loss). Admission control (NOT done) must refuse to start an owner when slots/entries would be evicted before followers restore.
- **PrefixBroker stays outside the engine.** It only orders requests (owner first) and knows task-tree semantics; correctness must not depend on it. The runtime gate is the safety net when the broker is absent or wrong. The broker remains a benchmark helper (`bench/agent_broker.py`), not engine code.
- **Open question (not decided):** whether the gate should key on exact token-prefix hash only, or on the longest common prefix of the waiting set. Only the former is implemented.

## Mandatory regression gate before any runtime change is proposed for main (added 2026-12-31)
1. Rerun `data/xe2_regression_r10/pfx_regress.json` protocol: greedy text with `-prefix_cache_entries 0` vs `8` must stay identical, and the 2nd/3rd request must still reuse >= 5,620 prompt tokens. The gate stays default-off, so this must hold with the gate both off and on.
2. Sampled runs are not byte-reproducible; only greedy equality counts as a pass/fail check. Near-tie divergences are reported separately with logits (not claimed as equal).
3. Evidence rule for STATUS_MATRIX: a row may say "done" only if a raw-data file in `docs/data/` contains the quoted number; otherwise it stays "NOT done" or "measured-1x".
