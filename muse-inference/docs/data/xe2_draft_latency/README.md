# Phase 5: DFlash draft (propose) latency - goal < 10 ms: NOT reached

Measured host propose time (SPEC_TIMING, probabilistic draft n_draft 7, 2 runs per cell, `propose_ms_layer_aware_kv.jsonl`):
| context | flat KV | layer-aware 2816 slots | layer-aware 4096 slots |
|---|---|---|---|
| 8K | 14.7 ms | 12.3 ms | 12.8 ms |
| 16K | 16.9 ms | 11.8 ms | 11.9 ms |
| 60K (earlier run) | 35 ms | | 12.3 ms |
The layer-aware KV removed the context dependence of the draft (its sliding layers read a <=4K-row table): 16.9 -> 11.8 ms at 16K, 35 -> 12.3 ms at 60K. What remains is the unitrace breakdown of round 3 (`docs/data/xe2_spec/p5_draft_latency.json`, figure `draft_latency_breakdown`): 6.0 ms of weight GEMMs for 2.3 GB of draft weights (390 GB/s achieved vs ~456 GB/s peak: at most ~1 ms to gain), 1.0 ms selector fp32 sgemm, 0.9 ms attention, 1.5 ms of ~150 small element-wise launches, 0.65 ms launch gaps, plus ~1.1 ms host launch/sync and the 448-byte proposal readback that cannot overlap with verify. Reaching <10 ms host time needs ~2 ms out of the 4 ms of non-GEMM work (fusing the element-wise chain, FP16 selector GEMM, a persistent command list); the earlier K-split experiment (16 -> 8/32 threads) was a failed hypothesis. These were not implemented in this round (an exported-graph change or a new fused kernel each, with the GEMM floor at ~5-6 ms). Not measured this round: a fresh unitrace of the layer-aware build.
