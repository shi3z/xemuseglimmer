# Phase 4 (round 9): OOM ladder - what was implemented, tested and not done

## Measured memory per rung (why the ladder is short)
Compute buffers (target + draft worst-case graphs, resident between steps): 486+78 MiB at prefill chunk 512, 894+78 MiB at 2048 (`../xe2_memory_plan`). Draft compute is 78 MiB. So: pausing DFlash frees <= ~0.1 GiB, shrinking the chunk 512 -> 128 about 0.1-0.15 GiB, releasing the whole compute workspace 0.4-1.0 GiB; checkpoints (window rows 39 KiB/slot + private global cells) and K/V growth are the multi-GiB items.

## Implemented and tested
* **Compute workspace release + rebuild** (`GgmlExecutor::release_compute_buffers` / `rebuild_compute_buffers`, patch `0019-oom-recovery/GgmlExecutor.cpp.compute_release.diff`): when a K/V growth is refused (the old + new K/V coexist during the staged re-allocation, which is where the 60K flat OOM of Report #7 happened), the scheduler's compute buffers are freed, the growth is retried with only the slack as headroom, and the buffers are reserved again. Compute buffers were never freed before.
* **Fault injection** (`KV_FAULT_GROW=n`: the first n K/V growths throw as if the device were full): greedy output of 4 prompts (4K-32K, 48 new tokens) with 0, 2, 4 refused growths and with DFlash + 3 refused growths is **byte-identical** (`fi0/fi2/fi4/fid.out`, identical md5), and every injected refusal is followed by a successful growth (`*.ladder.log`: 2, 4 and 3 ladder events, each re-reserving 407.8 MiB). So recovery adds no duplicate/missing token and no sampler-state change for greedy decoding.
* Earlier (Report #7, kept): checkpoint eviction on a memory refusal (`relieve_memory_pressure`), graduated headroom, restore of the old K/V from the host copy on a failed re-allocation, `MUSE_LIST_RETRY` driver retries, finish reasons.
* The previously failing real case (flat K/V, 60K, chunk 1024, no prealloc): now completes 6/6 turns at **24.0 GiB** peak (`p4_c1024.jsonl`); the ladder did **not** fire in that run, the earlier graduated-headroom retry sufficed. The compute-release path was therefore only exercised by fault injection, not by a naturally occurring OOM.

## Not done (stated plainly)
* Dynamic prefill-chunk reduction and DFlash pause at runtime: the scheduler's batch budget and the executor's step width are fixed at bootstrap and the reserved worst-case graph defines the compute buffers, so a runtime change needs a scheduler/executor rebuild; given the 0.1-0.15 GiB gain it was not worth it. The planner picks the chunk at startup instead.
* Graph-cache release as a separate rung (the compute release already drops all graphs).
* Host K/V offload (not needed up to 128K on one B60; relevant only for > ~250K context or > 32 agents x 60K).
* Fault injection of sampling-state correctness for *probabilistic* decoding (only greedy was compared byte-for-byte); injection points other than K/V growth (e.g. compute allocation failure mid-step).
* Predicted-vs-actual error is still coarse (rms 0.44 GiB, max 1.7 GiB); the phase-wise decomposition of the planner was not redone this round.
