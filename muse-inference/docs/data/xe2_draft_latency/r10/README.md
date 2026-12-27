# Round 10 Phase 4: draft latency decomposition (probabilistic DFlash, n_draft 7, 3.7K context, one B60)

## Device timeline (unitrace `--chrome-device-logging`, last 8 cycles; `unitrace_prob_dflash_cycle.txt`)
One draft call = **10.8 ms span, 10.2 ms device busy, 442 kernels**:
| part | ms | share |
|---|---|---|
| XMX/GEMM `mul_mat` (42 launches, weights 2.3 GB; includes the vocabulary projection ~1.9 ms) | 5.87 | 57% |
| attention: flash_attn_tile (5 launches) 1.59 + MKL sgemm (18 launches) 1.02 | 2.61 | 26% |
| elementwise / norm / copies: bin_bcast 156 launches 0.66, pad 0.30, top_k (selector) 0.19, quantize 0.16, cpy 0.10, rms_norm 0.06, get_rows 0.05 | ~1.6 | 15% |
Not separately visible as kernels: softmax and sampling of the draft distribution (inside the top_k / bin_bcast / get_rows launches) and memory allocation (none: persistent buffers).
**Floor:** 2.3 GB of draft weights at the measured 456 GB/s is 5.0 ms, so the GEMMs run at ~85% of the bandwidth floor. Reaching 8 ms of device time would need attention 2.6 -> ~1.2 ms *and* elementwise 1.6 -> ~0.6 ms *and* untouched GEMMs (5.9 ms): not possible without changing the weight bytes (a quality-changing experiment) or a large fused-kernel project; **the 8 ms goal is not reachable by kernel tuning alone** (best case ~7.7 ms with two large rewrites, each saving ~1 ms = 1.3% of a 75 ms cycle).
## Where the 14.5 ms host "propose" and the idle GPU come from
In-runner host propose is 14.5 ms vs 10.8 ms device: 3.7 ms of launch gaps/readback (the draft burst is followed by a 1.7 ms idle gap and 2 tiny ops before verify starts). The larger item is around **verify**: host `forward` = 59.1 ms (3 identical runs, +-0.1) vs 50.1 ms of device kernel time: ~8-9 ms per cycle in which the GPU is idle after the last verify kernel and before the 6.5 MB logits D2H copy is issued (6.8 ms gap in the timeline; the main thread is inside `urQueueFinish` in 30/30 gdb samples, with `sched_yield`, so it is runtime bookkeeping after the queue drained, not model code; GGML_SCHED_DEBUG shows a single SYCL split, no CPU fallback).
## Hypotheses tested (forward ms per verify, 3 reps each, 200 tokens; `forward_ms_variants.txt`)
| variant | forward ms | verdict |
|---|---|---|
| baseline | 59.1 / 59.2 / 59.2 | |
| `SYCL_UR_USE_LEVEL_ZERO_V2=1` | 58.0 / 61.7 / 58.3 | no change |
| `UR_L0_USE_IMMEDIATE_COMMANDLISTS=0` / `=1` | 59.5 57.7 58.0 / 57.4 85.5 57.7 | no change (one outlier) |
| `GGML_SYCL_ENABLE_GRAPH=1` | 59.5 / 61.8 / 62.0 | worse |
| wait on one barrier event instead of `queue::wait()` (`GGML_SYCL_SYNC_MODE=event`, diff in `sync_mode_experiment.diff`, default off) | 61.9 / 58.1 (host sync mean 40.0 vs 40.3 ms) | no change: the tail is not the queue-wait call |
Decode tok/s of these runs (35-63) varies more than any variant because the sampled acceptance differs per run; forward ms is the stable metric. **No variant is adopted.** Open item with the largest potential (~8 ms = 10% of a cycle): find what the runtime does after the verify graph drains (candidate: event/command-list recycling for the ~1560 submitted kernels; test by reducing the kernel count, e.g. fusing the 314 rms_norm + 365 quantize launches of verify, or submitting the graph as fewer command lists).

## Follow-up measurements that narrow the 8-9 ms host-side tail (negative results, `GGML_SYCL_SYNC_LOG=1`, default off)
* A plain SYCL micro-benchmark (in-order queue, 1561 trivial kernels, then `wait()` after the device went idle): **0.16-0.17 ms**, with and without `discard_events`. So there is no generic per-kernel event cleanup cost in the runtime; the hypothesis "queue::wait() bookkeeping for ~1560 events" is rejected.
* Inside the engine, for the 6,465,536-byte logits read-back: the host goes from the end of the synchronise call to the start of the copy in **0.002 ms**, and the copy itself (pageable host memory) takes **1.9 ms** (3.4 GB/s). So the 6.8 ms gap seen in the device timeline is not host work between sync and copy.
* Remaining: whatever precedes the end of the synchronise call (forward = 58.8 ms vs 50.1 ms of device kernels) - not located. Untried: a persistent pinned host staging buffer for the logits (would cut the 1.9 ms copy to ~0.5 ms: ~1.4 ms per cycle, ~2%), GPU-side top-k/top-p before read-back (read ~100 KB instead of 6.5 MB), fusing the ~680 rms_norm/quantize launches.
