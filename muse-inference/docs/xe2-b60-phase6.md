# B60 (Xe2) Phase 4–6 optimization notes

This fork adds an opt-in optimization patch set for Intel Arc Pro B60 (Xe2 / SYCL) on top of the
Xe2 work in `shi3z/xemuseglimmer`.

## Baseline

- ExecuTorch: `3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574`
- `llama.cpp` submodule: `171527522610996f5f0acf12334e185156ca8f44`
- Upstream Xe2 patches: `shi3z/xemuseglimmer` main (`c960d70`)
- Model: Muse Glimmer 1.5 30B `native-int4` + `dflash2` draft, single Arc Pro B60 24GB
- Server configuration for long-context tests: `max_context=98304`, `max_sessions=4`,
  `kv_storage=q4_1`, `dflash=1`, `dflash_n_draft=7`, `prefix_cache_entries=2`

The new patches are:

- `muse-inference/packaging/xpu/patches/0003-b60-phase4-6-sycl-optimizations.patch`
  (`llama.cpp`: SYCL kernels, oneDNN W8A8 prefill GEMM, fused Gate+Up/SwiGLU, Q4_1 KV dequant,
  attention masks, and related kernels)
- `muse-inference/packaging/xpu/patches/executorch/0004-b60-phase4-6-optimizations.patch`
  (ExecuTorch: sliding-window ring active-span handling, cache/prefix-cache fixes, DFlash2
  decode/prefill integration, serving options, and tests)

`configure_xe2.sh` applies the existing upstream patches first, then these new patches. The build
now enables oneDNN (`GGML_SYCL_DNN=ON`), which is required for the W8A8 and fused paths.

Additional requirement: install `intel-oneapi-dnnl-devel` in addition to the existing oneAPI and
oneMKL packages.

## Measured results

### Long-context needle-in-a-haystack (91,525 tokens)

- 6-query average prefill: **1,002.9 tok/s**, **91.27 s**
- Range: 998.0–1,016.5 tok/s; 6/6 answers correct
- Decode: **38.5 tok/s** average (37.3–39.5), DFlash2 enabled
- VRAM: 21,429.4 MiB, flat across the 6 queries
- Previous Phase 5A baseline: 735.6 tok/s / 124.43 s

### Throughput benchmark (llama-benchy 0.4.0)

Method: Muse Glimmer 1.5 30B `native-int4` with DFlash2 (`n_draft=7`), `q4_1` KV,
`max_context=98304`, `max_sessions=4`, `prefix_cache_entries=2`. The benchmark runs
`llama-benchy --pp 128 1024 --tg 128 256 --concurrency 1 2 4 --runs 3 --no-cache` with
`reasoning_effort=low`. Each value is the mean of 3 runs; PP and TG are tok/s.

| PP tokens | TG tokens | Concurrency | PP tok/s | TG tok/s |
|---:|---:|---:|---:|---:|
| 128 | 128 | 1 | 344.1 | 126.9 |
| 128 | 128 | 2 | 304.4 | 192.5 |
| 128 | 128 | 4 | 489.7 | 250.4 |
| 128 | 256 | 1 | 341.5 | 99.3 |
| 128 | 256 | 2 | 304.6 | 160.4 |
| 128 | 256 | 4 | 485.3 | 211.2 |
| 1024 | 128 | 1 | 1,123.7 | 130.4 |
| 1024 | 128 | 2 | 1,214.7 | 197.0 |
| 1024 | 128 | 4 | 1,179.9 | 279.3 |
| 1024 | 256 | 1 | 1,139.5 | 126.3 |
| 1024 | 256 | 2 | 1,240.1 | 195.3 |
| 1024 | 256 | 4 | 1,185.3 | 271.0 |

Mean TG across all 12 cells: **186.67 tok/s**. By concurrency: C1 **120.71**, C2 **186.33**,
C4 **252.98 tok/s**. Best cell: 279.27 tok/s.

### Quality and equivalence

- Official quality evaluation: 189/195 equivalent
    - JSON 60/60, tool calls 42/45, arithmetic 45/45, summarization 15/15, proofreading 27/30
    - The known tool-call case fails 3/3; the known proofreading miss is 3/3
- W8A8=0 vs W8A8=1 greedy equivalence: byte-identical on 27-, 1,012-, and 2,982-token prompts
- C++ tests (performance-guard subsets): batching 243/243, serving 301/301, cache 71/71,
  native engine 216/216 (includes the new off-graph ring active-span GPU test).
  The full unfiltered suite still reports 2 cache-codec and 2 engine-codec/exp failures;
  these were not isolated in this work.

### Single-stream context limits

- 0.8M (800,000) with DFlash2, step=2052, prefix-cache=2: starts and answers
- 1M (1,048,576):
    - `step=511`, `prefix-cache=0`, DFlash2: starts and answers
    - on-demand `offgraph_initial_capacity=-1`, step=2052, prefix-cache=2: starts and answers
    - pre-allocation with step=2052, prefix-cache=2: fails VRAM allocation
- Pre-allocation ceiling for step=2052 / prefix-cache=2: 860k succeeds, 880k fails

## Notes

- The optimization is intended for the B60 24GB single-GPU setup; it is not a general-purpose
  speedup claim for other GPUs.
- The ad-hoc B1 summary prompt can spend its full token budget in reasoning; the official B1 set
  passes 15/15. This is a prompt-specific behavior, not part of the official quality guard.
- The existing upstream benchmark numbers in the top-level README are unchanged; this document
  records the additional long-context and prefill optimization results.
