# Xe2 (Intel Arc Pro B60 / Battlemage) port

The native ggml engine builds with its SYCL backend and runs `native-int4` on Xe2. Build with
`packaging/xpu/configure_xe2.sh` (it applies `packaging/xpu/patches/*.patch` to ggml first).

## Environment
2x Arc Pro B60 (24 GB, 456 GB/s), Level Zero 1.18.40196, oneAPI 2026.2 (icpx), host Core i7-8700.
Model `meta-models/Muse-Glimmer-1.5-30B-ExecuTorch` `native-int4` (15.7 GB `model.ptn`, `dflash2.ptn` draft),
greedy, one GPU (`sycl:1`), ggml SYCL with `GGML_SYCL_F16=ON`, oneDNN off.
Method: `packaging/xpu/bench_stats.sh` (engine-reported prefill/decode time).
Profiles: unitrace (`-d`, `--chrome-device-logging`). VTune could not be used: it does not recognise the host CPU,
so no hardware counters (XMX activity, stalls) were collected.

## Findings
1. The model is **dense** (52 layers, no experts). Plain decode reads all 15.7 GB per token; at 456 GB/s that is
   34.4 ms/token. Measured device time is ~34 ms/token (MLP gate+up ESIMD kernel ~17 ms, XMX GEMV ~17 ms), i.e.
   **the single-sequence kernels already sit on the bandwidth roofline.** Wall time is ~40 ms/token (~25 tok/s).
   Kernel-level work cannot improve plain decode much; only reading fewer weight bytes per token can.
2. DFlash (speculative decoding) is the lever: 5 tokens accepted per verify on code, so ~5x fewer weight reads.
   But the draft model's weights only ever see 16 activation columns. `should_reorder_tensor` allowed the reordered
   layout only for <= 8 columns, so these weights were never reordered and every draft matmul ran
   dequantize-to-fp16 + generic oneMKL GEMM (`dequantize_row_q4_K_sycl` + `gemm_f16f16f32_nocopy`, ~1.4 s of device
   time per 200 tokens).
3. Fix (`patches/0001`): allow reorder for XMX-capable types up to `GGML_SYCL_XMX_MAX_COLS` (80) columns and
   bootstrap it before dispatch.

## Results
Measured with the engine's own accounting (`packaging/xpu/bench_stats.sh`, `[stats]` line: `completion_tokens / decode_ms`),
200 new tokens, greedy, one B60, code prompt, DFlash `n_draft=7`; 3 reps each, spread under 1%.

| configuration | decode tok/s |
|---|---|
| plain decode (no DFlash) | 24.8 |
| DFlash, before patch (`GGML_SYCL_XMX_MAX_COLS=8` reproduces it) | 50.5 |
| DFlash, after patch 0001 | **82.3** |

After/before 1.63x; after/plain 3.3x. The draft length matters and is prompt dependent (1 rep each, decode tok/s):

| n_draft | 3 | 5 | 7 | 11 | 15 |
|---|---|---|---|---|---|
| code prompt | 63.6 | 81.0 | 82.6 | 94.7 | 97.4 |
| prose prompt (TCP vs UDP) | 50.2 | 54.5 | 51.2 | 49.6 | 46.8 |

The default (7) is left unchanged; a fixed better value does not exist across these two prompts.
(An earlier estimate that differenced the wall time of 1-token and N-token runs was too noisy and is superseded.)
Prefill is ~3.0-3.6 s for 11-16 prompt tokens: that is first-call cost (weight reorder, JIT), not throughput, and TTFT
for a warm engine is not measured. VRAM and two-GPU use are not measured.

## Correctness
Speculative verification batches rows differently from 1-row decoding, so greedy output can diverge from plain
greedy at near-ties; this is true of both paths. `packaging/xpu/check_greedy.py` (4 prompts x 200 tokens) measured the
common prefix with plain greedy: before 1447/3476 characters, after 2149/3476. The patch did not make agreement
worse, but DFlash output is not bit-identical to plain decoding on either path. No logit/KL or quality benchmark was run.

## Prefill (measured, not optimised)
2729-token prompt: 7.5 s; the slope between a 689- and a 2729-token prompt is ~609 tok/s (~35 TFLOPS of fp16, roughly
4/10 of the XMX peak), plus ~2.9 s of fixed first-call cost. Device time in the 2729-token run: oneMKL
`gemm_f16f16f32` 2.07 s, `dequantize_row_q4_K` 0.95 s, fp32->fp16 convert 0.22 s, attention ~0.33 s.
The fused dequant-GEMM kernel in ggml covers N <= 64 columns only (`GGML_SYCL_FG_MAX_N`), so long prefill chunks still
write fp16 weights and read them back; a fused large-N kernel could save most of the 0.95 s, an estimated 10-15% of
prefill. Not implemented.

## Failed hypotheses
- **AOT (`-DGGML_SYCL_DEVICE_ARCH=bmg-g21`)** to remove the JIT warm-up and enable the XMX dequant-GEMM tiles: the
  build succeeds (8.5 min) but the worker aborts at the first kernel with `No device image found for external symbol
  frexpf`; a minimal AOT program with `frexpf` works, so the cause is in this module's link. Not resolved, so the JIT
  build is what all numbers above use. It would not change prefill anyway (see above).
- **Kernel-level work on plain decode**: not attempted, because the device time (~34 ms) is already at the 34.4 ms
  bandwidth floor of the 15.7 GB of weights.
- **VTune**: unusable here (host CPU not recognised), so XMX utilisation and stall counters are unmeasured.

## Not done / next
- Host-side idle between verifies: re-measured in round 2 (below); the old ~26 ms figure was a tracing artefact.
- Adaptive `dflash_n_draft` (best value is 15 for code, 5 for prose), batching several sequences, INT8 KV: untested.
- The ~2.9 s first-call cost (JIT + weight reorder) is not analysed; it dominates short-prompt TTFT.
- Integration into the Python wrapper (`installed_backend`, wheel packaging, catalog entry for an xpu variant, tests) is
  not done; only the native engine is built and run directly, with the runner binary.

# Round 2: accuracy, host idle, one bottleneck

Baseline kept as git tag `baseline-82tps` (82.3 tok/s, `n_draft=7`, code prompt). Out of scope this round: model
changes, large refactors, AOT retry, two-GPU. Diagnostics added (ExecuTorch patch `executorch/0002`, inert unless the
env var is set): `SPEC_TIMING=1` (host phase timers) and `LOGIT_DUMP=<file>` (full logit rows of every plain decode and
every verify). Tools: `bench_cycle.sh` (per-cycle metrics), `compare_logits.py`, `accuracy_suite.py`.

## 1. Accuracy of verify (4 prompts x 200 tokens, greedy)
Method: dump the logits of plain 1-row greedy decoding (reference), and of every DFlash verify. A verify row is compared
only if its whole context (prompt, committed tokens, proposed tokens) equals the plain run's, so these rows measure the
numerical error of verify alone. After the first token that differs from plain greedy the contexts differ, those rows
are excluded (autoregressive divergence is reported separately). The reference is the plain GEMV path, not an fp32 oracle.

| configuration | rows | top-1 agree | top-5 set equal | max abs logit err | mean row-max abs err | KL mean | KL max |
|---|---|---|---|---|---|---|---|
| n_draft=7, default (K split 32) | 482 | 99.38% | 92.3% | 1.38 | 0.271 | 3.99e-4 | 1.10e-2 |
| n_draft=7, `GGML_SYCL_XMX_KS=8` | 522 | 99.43% | 93.3% | 1.35 | 0.278 | 3.95e-4 | 6.9e-3 |
| n_draft=15 (16-row verify, XMX) | 438 | 99.09% | 92.9% | 0.60 | 0.244 | 2.25e-4 | 7.0e-3 |
| n_draft=15, legacy dequant-fp16+MKL (`GGML_SYCL_XMX_MAX_COLS=8`) | 477 | 99.37% | 94.3% | 4.20 | 0.232 | 1.37e-4 | 3.3e-3 |

(The reference top-1 is always inside the DFlash top-5.) Reading: the fused/XMX verify and the old fp16-expansion verify
have the same error level (the fp16 path has worse outliers, 4.2 vs 0.6 logits, and a lower mean KL); neither is
bit-exact with plain decoding. The rows are not the same set across configurations (each stops where its own greedy
output leaves the plain trajectory), so differences of a few tenths of a percent are not significant.

First divergence from plain greedy (generated token index; plain top-1 minus top-2 logit gap at the deciding row):

| prompt | n_draft=7 default | n_draft=7 KS=8 |
|---|---|---|
| code (prime) | 18 (gap 0.027) | 18 (gap 0.027) |
| TCP/UDP | none in 200 | none in 200 |
| Romeo & Juliet | 195 (gap 0.046) | 195 (gap 0.046) |
| Mars | 57 (gap 0.137) | 99 (gap 0.129) |

(An earlier experiment that applied the K-split change to every width up to 8 columns, not just the 8-column tile,
matched plain greedy for all 200 tokens on two of the four prompts; it is a different configuration and is not the one
tabulated.) Every divergence is at a near-tie of 0.03-0.14 logits, which the 0.2-0.5 logit verify noise flips. So the
visible output differences are autoregressive consequences of small verify-level noise, not of a gross error.
Not done: a direct row-by-row comparison of the fused kernel and the fp16 path on the *same* verify input (their
trajectories differ, so only the comparison against the plain reference above is available); no task-quality benchmark.

## 2. Host-side idle per verify
Untraced, per cycle (n_draft=7, code prompt, engine timers, mean of 3; diagnostics on): cycle ~61 ms (59.2 ms with the
diagnostics off) = verify 48.3 + draft 12.4 + host (accept/commit, scheduling) 0.4. Inside the engine, `graph_compute` is essentially the whole verify (uploads 0.11 ms,
output staging 0.01 ms, logits D2H 1.0 ms), there are no CPU-side ggml ops (`GGML_SCHED_DEBUG`: one split, all SYCL1),
and nothing allocates per cycle.
unitrace device timeline (kernel durations are tracing independent): per cycle the GPU is busy 54.3 ms (verify 45.5,
draft 8.7), so **GPU idle is cycle - busy = ~4.9 ms (8%) at n_draft=7 (59.2 - 54.3) and ~6.9 ms (10%) at n_draft=15
(66.4 - 59.5)**; this assumes tracing leaves kernel durations unchanged, which is not checked. Where, in a
representative cycle: 3.4 ms before the draft starts (accept+commit 0.45 ms, draft input prep ~2.7 ms of pure CPU),
1.9 ms between the draft and the verify (the 448-byte draft-token D2H and host argmax), and ~4.4 ms of 2-3 us gaps
between ~2000 kernel launches (launch API time ~7.5 ms per cycle, overlapped with execution, not additive). Waiting in
`zeEventHostSynchronize`/`zeCommandListHostSynchronize` (~37 ms per cycle) is the host waiting for the GPU, not idle GPU.
**The earlier ~26 ms per verify is not reproduced.** It came from traced timelines: under unitrace a cycle takes 70-72
ms instead of 59-61 ms, and the extra ~12-14 ms is a pure-CPU stretch between the last verify kernel and the logits D2H
that does not exist untraced (the engine's untraced forward timer, 47.6 ms, equals the GPU span of the verify, 47.2 ms).

## 3. The one bottleneck chosen, and the minimal patch
No single host item dominates the ~6-9 ms of idle (two sync points, ~2000 launches), and SYCL command graphs
(`GGML_SYCL_ENABLE_GRAPH=1`) made it worse (78-79 vs 82 tok/s). The largest single item is device time of the verify
GEMM: 38.9 of 45.5 ms of verify busy time is `xmx_mul_mat_launch_ks` (365 launches), i.e. 404 GB/s effective for 15.7 GB
versus ~462 GB/s for the plain GEMV path, ~5 ms above the weight-stream floor.
Patch `0002`: the K-split thread count of the 8-column XMX tile (verify of 7 drafted tokens) becomes tunable,
`GGML_SYCL_XMX_KS={4,8,16,32}` (default 32 = unchanged). Sweep at n_draft=7, verify ms per cycle: 32 -> 48.2, 16 -> worse
(77.5 vs 81 tok/s), **8 -> 45.5-46.0 (-5%)**, 4 -> 79.7 tok/s. Other widths (n_draft 3, 5, 15) moved by less than the noise.
Mechanism not isolated (no hardware counters).

**Not adopted as default.** The verify is faster, but the changed rounding order moves greedy trajectories and the
draft acceptance moves with them (code prompt 57.1% -> 51.3%), so end-to-end:

| n_draft=7 | default | KS=8 |
|---|---|---|
| code prompt, tok/s (3 runs, no diagnostics) | 82.4 / 82.3 / 82.4 | 79.5 / 79.9 / 79.7 |
| TCP/UDP, Romeo, Mars (1 run each, same acceptance on the first two) | 50.9 / 35.5 / 48.8 | 52.9 / 37.2 / 44.1 |
| 4 prompts, total tokens / total decode time | 49.5 | 49.3 |

At equal acceptance the gain is +4-5% (TCP/UDP, Romeo); where acceptance dropped it is negative (Mars -9.6%). With 4
prompts the net is flat, so no end-to-end gain is demonstrated and the default stays 32. A larger prompt set is needed
to decide. The KS=8 outputs were no less accurate (section 1).

## 4. Measurements (before = default, after = `GGML_SYCL_XMX_KS=8`; code prompt, 200 tokens, 3 runs each)
Absolute speed from `bench_stats.sh` (no diagnostics); per-phase times from `bench_cycle.sh` (diagnostics on, which
cost ~2-4% of speed, so phase times are a little larger than in untraced production).

| | n_draft=7 before | n_draft=7 after | n_draft=15 before | n_draft=15 after (control: knob does not apply) |
|---|---|---|---|---|
| decode tok/s | **82.4** (±0.1) | 79.7 (±0.2) | **97.1** (±0.2) | 97.0 (±0.6) |
| committed tokens per verify | 4.88 | 4.55 | 6.45 | 6.45 |
| acceptance rate (accepted/proposed) | 57.1% | 51.3% | 37.8% | 37.8% |
| verify latency, ms | 48.3 | 46.0 | 54.5 | 54.5 |
| draft latency, ms | 12.4 | 11.9 | 13.9 | 13.8 |
| host overhead (accept, commit, schedule), ms | 0.4 | 0.4 | 0.6 | 0.6 |
| GPU busy / idle per cycle, ms (idle = untraced cycle - traced busy) | 54.3 / 4.9 | 52.0 / 5.0 | 59.5 / 6.9 | 59.5 / 6.9 |
| E2E, prefill + 200-token decode, ms (mean of 3) | 5480 | 5580 | 5340 (one 3.6 s prefill) | 5150 |

Prefill is dominated by the ~3.0 s first-call cost, identical in all columns. **Goal "code > 100 tok/s": not reached**
(97.1 at n_draft=15; 82.4 at the default n_draft=7).
Reproduce: `bench_stats.sh <build> M T sycl:1 3 200 -- -dflash -dflash_draft D -dflash_n_draft 7` and the same with
`GGML_SYCL_XMX_KS=8`; `bench_cycle.sh <build> M D T sycl:1 3 200 7 GGML_SYCL_XMX_KS=8`;
`accuracy_suite.py <build> M D T sycl:1 <workdir> 200`; traces with `unitrace --chrome-call-logging
--chrome-device-logging --output-format json`.

## Round 2 failed hypotheses
- Host-side idle of ~26 ms per verify: tracing artefact (above); real idle is 6-9 ms and spread out.
- `GGML_SYCL_ENABLE_GRAPH=1` (SYCL command graphs) to cut launch overhead: 78-79 tok/s vs 82, slower.
- Smaller K split for the 8-column tile: 16 and 4 threads are worse than 32; 8 is faster per verify but not end to end.
- n_draft 3/5/15 with a smaller K split: within noise (<= 1 ms per verify).
- A nuisance found: touching the cmake cache (`GGML_SYCL_DEVICE_ARCH` left over from the AOT test) made ninja rebuild
  ggml-sycl as AOT; unset it before building, and a killed ninja deletes its output library.

# Round 3: where the DFlash cycle goes, draft length, adaptive draft length

Baseline kept: tag `baseline-82tps` (n_draft=7, 82.3 tok/s on the code prompt). All numbers: Arc Pro B60 (`sycl:1`), JIT build,
Muse-Glimmer-1.5-30B Q4_K + dflash2 draft, greedy unless stated, 3 runs per cell (greedy runs are deterministic, so the spread is
tiny; it is not a confidence interval over prompts). Reproduce: `packaging/xpu/dflash_sweep.py`, graphs/tables with
`packaging/xpu/dflash_report.py`. Raw data: `docs/data/xe2_round3/*.jsonl` (one JSON object per run).

## 1. Cost structure of a DFlash cycle

**Supported n_draft.** The draft block is 16 tokens, so the engine accepts at most 15 proposals per cycle
(`blocks of 16 make at most 15`; 31, 23, 19 are refused at start-up with error 18). The sweep therefore covers 1, 3, 5, 7, 9, 11, 15
(and 2, 4, 6, 8, 10, 12, 13, 14 on the code prompt only, to fill in the verify-cost curve). Raising the limit would need a draft with a
larger block, i.e. a model change, which is out of scope.

**Method.** Two passes per cell: tok/s and E2E (prefill + decode) from a clean run (no diagnostics), and verify / draft / other ms,
committed tokens per cycle, acceptance from a `SPEC_TIMING=1` run (diagnostics cost ~2-4%). "draft" is the host time of the ahead
`propose` call, "other" is cycle time minus verify minus draft. Peak VRAM is the sum of `drm-total-vram` over the process' DRM fdinfo, polled at 20 Hz.
200 generated tokens. Plain greedy decode: 24.8 tok/s on all four prompts (3 runs each, 24.7-24.95), peak VRAM 16.1 GB; DFlash adds 2.5 GB (draft weights + buffers), independent of n_draft.

| prompt | n | tok/s (clean) | verify ms | draft ms | other ms | committed/cycle | accept % | E2E ms | VRAM MiB |
|---|---|---|---|---|---|---|---|---|---|
| code | 1 | 40.4 ±0.1 | 38.5 | 8.8 | 0.1 | 1.92 | 92.3 | 8237 | 18594 |
| code | 3 | 63.2 ±0.1 | 41.1 | 9.5 | 0.2 | 3.23 | 74.2 | 6511 | 18594 |
| code | 5 | 80.8 ±0.4 | 43.0 | 9.8 | 0.3 | 4.35 | 67.4 | 5981 | 18594 |
| code | 7 | 81.1 ±0.9 | 48.2 | 10.7 | 0.4 | 4.88 | 57.1 | 5593 | 18594 |
| code | 9 | 91.5 ±0.7 | 50.4 | 11.1 | 0.5 | 5.71 | 54.3 | 5499 | 18594 |
| code | 11 | 94.8 ±0.6 | 51.6 | 11.3 | 0.5 | 6.06 | 46.3 | 5308 | 18594 |
| code | 15 | 96.4 ±0.5 | 54.4 | 11.5 | 0.6 | 6.45 | 37.8 | 5356 | 18594 |
| nl | 1 | 35.1 ±0.1 | 38.4 | 9.2 | 0.1 | 1.68 | 67.2 | 8878 | 18594 |
| nl | 3 | 43.0 ±0.2 | 41.1 | 9.7 | 0.2 | 2.20 | 39.6 | 7808 | 18594 |
| nl | 5 | 42.9 ±0.5 | 43.0 | 9.9 | 0.2 | 2.30 | 25.7 | 7806 | 18594 |
| nl | 7 | 40.2 ±0.3 | 48.2 | 10.4 | 0.2 | 2.38 | 19.6 | 8080 | 18594 |
| nl | 9 | 43.7 ±0.2 | 50.6 | 10.8 | 0.2 | 2.70 | 18.8 | 7720 | 18594 |
| nl | 11 | 42.8 ±0.2 | 51.8 | 10.9 | 0.2 | 2.70 | 15.4 | 7803 | 18594 |
| nl | 15 | 41.0 ±0.1 | 54.5 | 11.1 | 0.2 | 2.70 | 11.3 | 7957 | 18593 |
| math | 1 | 40.5 ±0.0 | 38.5 | 8.9 | 0.1 | 1.92 | 91.3 | 7958 | 18578 |
| math | 3 | 66.5 ±0.0 | 41.2 | 9.6 | 0.3 | 3.39 | 80.2 | 6021 | 18578 |
| math | 5 | 94.1 ±0.0 | 43.1 | 9.7 | 0.4 | 5.00 | 79.5 | 5152 | 18578 |
| math | 7 | 90.8 ±0.0 | 48.3 | 10.7 | 0.5 | 5.41 | 63.3 | 5225 | 18578 |
| math | 9 | 103.7 ±0.1 | 50.5 | 11.1 | 0.6 | 6.45 | 61.6 | 4940 | 18578 |
| math | 11 | 108.0 ±0.1 | 51.9 | 11.4 | 0.6 | 6.90 | 55.2 | 4903 | 18578 |
| math | 15 | 99.6 ±0.0 | 54.8 | 11.6 | 0.6 | 6.67 | 39.3 | 5037 | 18578 |
| json | 1 | 41.0 ±0.0 | 38.5 | 8.8 | 0.1 | 1.94 | 93.2 | 7892 | 18578 |
| json | 3 | 70.2 ±0.1 | 41.1 | 9.4 | 0.3 | 3.57 | 86.3 | 5853 | 18578 |
| json | 5 | 93.9 ±0.2 | 43.1 | 9.8 | 0.4 | 5.00 | 79.5 | 5138 | 18578 |
| json | 7 | 98.9 ±0.2 | 48.3 | 10.8 | 0.5 | 5.88 | 69.3 | 5042 | 18578 |
| json | 9 | 106.8 ±0.1 | 50.5 | 11.3 | 0.5 | 6.67 | 62.6 | 4882 | 18578 |
| json | 11 | 107.9 ±0.1 | 51.8 | 11.5 | 0.6 | 6.90 | 53.3 | 4900 | 18578 |
| json | 15 | 115.1 ±0.0 | 54.5 | 11.7 | 0.6 | 7.69 | 44.4 | 4746 | 18578 |

Graphs (PNG + SVG in `docs/img/xe2/`): `draft_length_vs_throughput`, `draft_length_vs_acceptance`, `cycle_latency_breakdown`,
`acceptance_by_position`, `fixed_vs_adaptive`.

What the cost structure says:
- **Verify cost grows ~0.9 ms per extra row, with a step at 6-8 rows**: n=1..15 -> 38.5, 40.6, 41.1, 42.5, 43.0, 46.1, 48.2, 49.8, 50.4, 51.0, 51.6,
  52.4, 53.1, 53.8, 54.4 ms (identical on every prompt). Draft cost is 8.8 -> 11.7 ms; "other" is below 1 ms. A cycle is 47-67 ms.
- **n_draft=7 (the round-1 choice) sits on the worst point of that curve**: it pays the 8-row step (+5 ms over n=5) and loses to n=9 by 8-14% on every
  prompt. The engine's own default (`--dflash_n_draft 0` = 15) was already 18% faster than the documented n=7 on code (96.9 vs 82.3 tok/s).
  Best fixed n per prompt (200 tokens, measured grid): code 15, natural language 9, math 11, JSON 15.
- **Acceptance per position falls fast on prose, slowly on structured output.** P(first j proposals all accepted) at n=15 (one greedy trajectory per prompt, ~31-74 cycles, so noisy):
  code 0.81, 0.68, 0.65, 0.52 ... 0.10 at j=15; natural language 0.69, 0.39, 0.27, 0.14 ... ~0 beyond j=8. More proposals cannot help natural language: it commits 2.7 tokens/cycle at best.
- **Run-to-run structure.** Because the draft is conditioned on where the previous cycle ended, committed tokens per cycle is not monotonic in n
  (math: 6.90 at n=11, 6.67 at n=15): +-8% between neighbouring n is trajectory noise, not a property of the kernel.
- The code prompt is limited to ~97 tok/s: verify 54 ms + draft 12 ms for 6.45 committed tokens. 100 tok/s is reached only on math (108, n=11) and JSON (115-119, n=15).
  **The goal ">100 tok/s on code" is not met** (best 97.1).

## 2. Adaptive draft length (opt-in, `DFLASH_ADAPTIVE=1`)

Patch `executorch/0003`. After every verify, per-position decayed counts (decay 0.95 per cycle, prior weight 3) give q_j = P(position j accepted | j-1 accepted);
the controller picks the n in 1..n_draft maximising E(n)/T(n), E(n) = 1 + sum_{j<=n} prod_{i<=j} q_i and
T(n) = verify_ms(n) + draft_ms. verify_ms(n) starts from the measured table above and is updated online (EMA 0.15) from the engine's own host timers;
a change needs a 3% better rate. It optimises tokens per second, not acceptance rate. Start with `-dflash_n_draft 15`.

**Cost of changing n.** No recompilation or reallocation is visible (all kernels are in the JIT module at start-up; first visit of a new n costs roughly 1-3 ms, confounded by cold start).
But alternating n between 7 and 15 every cycle (`DFLASH_ALT=7,15`, forced) makes every verify 3.5-6.4 ms slower (n=7: 48.2 -> 52.5-54.6, n=15: 54.4 -> 57.9-60.2; 2 runs),
i.e. **a change of shape costs ~4-6 ms**, which is why the controller uses hysteresis. (Likely the ggml graph / buffer re-plan on a shape change; not profiled.)
A stable controller changes n a handful of times per run.

**Fixed vs adaptive** (greedy, tok/s, 3 runs; "best fixed" is the best of the 200-token grid above, so it is an oracle chosen after the fact):

| prompt | tokens | fixed 7 | fixed 15 (default) | best fixed | adaptive |
|---|---|---|---|---|---|
| code | 200 | 82.3 | 96.9 | 97.0 (15) | 95.8 |
| code | 1024 | 78.8 | 95.3 | 95.3 (15) | 94.1 |
| natural language | 200 | 40.5 | 41.1 | 43.9 (9) | 44.8 |
| natural language | 1024 | 41.9 | 33.8 | 37.1 (9) | 42.4 |
| math | 200 | 91.0 | 99.6 | 108.0 (11) | 98.3 |
| math | 1024 | 90.1 | 96.6 | 97.2 (11) | 97.1 |
| JSON | 200 | 98.9 | 115.1 | 115.1 (15) | 105.6 |
| JSON | 1024 | 91.1 | 118.9 | 118.8 (15) | 112.5 |

Reading: adaptive removes the bad cases of a fixed length (natural language at 1024 tokens: +25% over fixed 15, which loses 20% to fixed 7 there)
and is never far below the better fixed choice, but on high-acceptance prompts it settles on n=10-14 and loses 1-8% against n=15 (code -1%, JSON -5 to -8%, math -1% / 0%).
It does not beat a well-chosen fixed n=15 on average, and **under sampling (temperature 0.7, top-p 0.9) it was worse**: code 68.2 vs 83.3 tok/s (fixed 15; plain 24.5, fixed 7 81.3), natural language 39.4 vs 44.7 (fixed 15,
+-17 run-to-run). Sampling spreads are large (+-7 tok/s), DFlash itself stays 3.3-3.4x (code) / 1.5-1.8x (natural language) over plain.

Decision: **kept as an opt-in env knob, default off.** The recommended default is `n_draft` unset (= 15) rather than 7.
Accuracy of the adaptive path (below) is not worse.

## 3. The draft model

unitrace of one draft call (n_draft=7 trace from round 2, device time 8.75 ms of a 59 ms cycle; host time 10.7-11.7 ms):

| part | device ms | notes |
|---|---|---|
| XMX GEMMs (42 launches) | 5.9 | 2.3 GB of draft weights at 456 GB/s is 5.0 ms; achieved ~390 GB/s overall |
| of which vocabulary projection | 1.9 | one launch, ~300 GB/s, the largest op of the draft |
| `sgemm_nocopy_tn` (oneMKL fp32, not XMX; attention scores/values, 2 per layer) | 0.96 | 10 launches, ~95 us each |
| `bin_bcast` (156 launches, ~4 us), `pad`, `top_k`, copies, quantize | ~1.9 | launch-bound small kernels |

The draft is 15% of a cycle and its GEMMs are within ~25% of the bandwidth floor, so even a perfect GEMM would save ~1 ms (<2%) per cycle;
the visible part of the host time is the 448-byte D2H readback of the proposals (~1.9 ms gap), which cannot overlap because verify needs the tokens.

**Hypothesis tested (the one): K-split of the 16-column XMX tile** (used by the draft and by every verify with n >= 8). A `GGML_SYCL_XMX_KS16` knob selecting 8 or 32 threads (default 16), code prompt, 3 runs each, diagnostics on:

| KS16 | n=9 verify / draft ms, tok/s | n=15 verify / draft ms, tok/s |
|---|---|---|
| 16 (default) | 50.3 / 11.2, 92.2 | 54.3 / 11.6, 97.0 |
| 8 | 49.8 / 11.0, 93.2 | 54.1 / 11.9, 90.9 (acceptance changed: 34.7% vs 37.8%) |
| 32 | 53.7 / 12.9, 85.0 | 57.8 / 12.9, 85.1 |

Result: **the default of 16 is already the best; failed hypothesis, not committed** (source change reverted). 8 is within noise on device time, 32 is 7% slower.
Candidates that remain (none tried): replacing the draft's fp32 sgemm attention by an XMX/ESIMD kernel (<=1 ms), fusing the ~150 tiny elementwise kernels (~1-2 ms of launch gaps), shape-stable graphs for the 4-6 ms shape-change cost.

## 4. Accuracy gate (reference for acceptance: top-1 99.4%, mean KL ~4e-4 of round 2)

Teacher-forced rows against plain greedy, 4 prompts x 200 tokens (same prompts/method as round 2):

| config | rows | top-1 | top-5 set | max abs err | KL mean | KL max |
|---|---|---|---|---|---|---|
| n=7 default (round 2) | 482 | 99.38% | 92.3% | 1.38 | 3.99e-4 | 1.10e-2 |
| n=15 / n=11 (identical numerics) | 438 | 99.09% | 92.9% | 0.60 | 2.25e-4 | 7.0e-3 |
| n=15 adaptive | 695 | 99.57% | 92.9% | 3.05 | 3.32e-4 | 9.8e-3 |

1024 tokens (rows up to the first divergence, so only ~450 rows per config): n=15 99.09% / KL 2.25e-4; adaptive 99.12% / KL 2.68e-4, max abs err 0.89.
No config is worse than the round-2 reference in top-1 or KL. The 3.05 max-abs-error is one outlier row of the adaptive run (rows run through different kernels as n changes); KL max stays below the reference.
First divergences remain at near-ties (top1-top2 gap 0.003-0.23 logit). Not measured: task-quality benchmarks; a fp32 oracle.

## Round 3 failed / negative hypotheses
- Fixed n=7 as the "default" - it is the worst point of the verify-cost curve (see section 1).
- 16-column K-split (KS16 = 8 or 32) - no gain.
- Adaptive length beating the best fixed n - no; it protects against a bad fixed n (prose) and is neutral-to-slightly-negative elsewhere; negative under sampling.

## Remaining bottleneck
Verify (45-50 ms of device time per cycle, weight-bandwidth bound at 8-16 columns) is 80% of a cycle; draft 15%, everything else <2%.
Next experiments in order of expected size: shape-stable verify graphs (4-6 ms per shape change, only matters for adaptive), larger draft block (needs a new draft: out of scope here), draft-side fusion (<=2 ms).

Final-binary check after reverting the KS16 experiment: code, 3 runs, n=7 81.5 tok/s, n=15 96.0 tok/s (consistent with the sweep).

# Round 4: Decode cleanup and Prefill baseline

All numbers: one Arc Pro B60 (`sycl:1`), Muse-Glimmer-1.5-30B native-int4 (Q4_K, 15.7 GB), oneAPI 2026.2, JIT build.
Raw data: `docs/data/xe2_round4/`; graphs: `docs/img/xe2_round4/` (PNG+SVG).

## 4.1 Decode / verify (adopted)
- **Shape-change cost.** With `max_cached_graphs=1` a verify-shape change costs `build_graph` + scheduler grow (~1.9 ms/call
  averaged) plus `activate` (reserve 0.64 + alloc_graph 0.35 ms per activation); GPU time is unchanged. `GGML_MAX_CACHED_GRAPHS=4`
  removes most of it (+4 ms -> +1.4 ms per switch), E2E +0.3-0.8 %, VRAM unchanged. A fixed physical shape (padding n=7 to 16 rows)
  costs ~6 ms per verify, more than the switch itself, so it was rejected by the micro-benchmark and not implemented.
- **Verify kernel breakdown (n=7, 8 rows, 43.3 ms device):** XMX GEMM 36.6 ms (365 launches, ~429 GB/s = 94 % of 456 GB/s), memcpy 2.0,
  props kernel 1.45, quantize_row_q8_1 1.0, rms_norm 0.9, flash-attn only 0.09. 8 rows are at the bandwidth floor.
- **`nc_wide` 7 -> 17 (patch 0003, adopted).** Q4_K/Q6_K used the large GRF (256) from NC=7, which is slower for 8-16 columns.
  Verify n=7: 48.2 -> 44.6 ms, n=15: 54.4 -> 53.8 ms; E2E at n=7 +6.7..7.7 %, at n=15 +1.8..2.6 %; plain decode unchanged;
  accuracy bit-identical (n=7: 99.378 % top-1, KL 3.99e-4; n=15: 99.087 %, KL 2.25e-4).
- **Freeze after K cycles:** NL +20 %, code +0.7 %, but math -11 % and JSON -8 % (locks in an early bad choice) -> not adopted.
- **3.05 max-abs-error outlier:** not reproducible (timing-dependent controller). Forced cycling over all tile widths (~1,100 teacher-forced
  rows): mean error 0.24-0.28 at every width, per-width max 0.44-1.51, worst rows are low-probability tokens. Heavy tail of one distribution,
  not tied to a width or kernel; no single op isolated. Not measured: per-layer hidden-state comparison, sampling (t=1.0) check at the new defaults.

## 4.2 Prefill baseline (warm, one process, greedy)
Prompt = slices of ExecuTorch markdown docs; token counts from the engine's `[stats]`; TTFT = engine `prefill_ms`. Median of 3 runs
(1 run at >= 16384). Scheduler chunk is 507 rows (`max_step_tokens` = 511 from the exported graph, minus 4 decode rows).

| prompt tokens | plain tok/s | TTFT (s) | DFlash on tok/s | peak VRAM plain / DFlash (GiB) |
|---|---|---|---|---|
| 147 | 375 | 0.39 | 364 | 15.9 / 18.8 |
| 509 | 653 | 0.78 | 621 | 15.9 / 18.8 |
| 976 | 604 | 1.62 | 576 | 16.0 / 18.9 |
| 1,942 | 605 | 3.21 | 579 | 16.1 / 19.1 |
| 3,694 | 591 | 6.25 | 571 | 16.1 / 19.1 |
| 6,941 | 565 | 12.3 | 547 | 16.4 / 19.4 |
| 14,478 | 491 | 29.5 | 475 | 17.1 / 20.2 |
| 29,719 | 386 | 77.0 | 375 | 18.4 / 21.9 |
| 60,756 | 264 | 230 | out of memory (no result) | 20.8 / - |

Not measured at the requested 65,536 exactly (prompt came to 60,756 tokens); 128-token prompts were 147 tokens.
DFlash costs 3-4 % of prefill (draft model prefill) and ~3 GiB VRAM.

### Cold vs warm
The first request of a process pays 2.9 s of Level Zero `zeModuleCreate` (unitrace: 16 calls, 3.5 s total, three modules of 0.9-1.3 s each; all
other host API time is < 0.2 s of the 2.9 s). It recurs in every process even though `~/.cache/neo_compiler_cache` is populated (no new cache file is
written), and `SYCL_CACHE_PERSISTENT=1` segfaults the runner, so no cache fix was attempted (out of scope). Adopted: **start-up warm-up**
(`MUSE_WARMUP=1`, patch 0005): one 8-token generation on a scratch ~400-token prompt before serving. First request of a 16-token prompt:
2975 ms -> 61 ms TTFT; warm-up itself costs ~4.1 s once at server start. A first process-level run after rebuilding libggml-sycl pays a further 20-30 s JIT.
The warm-up prompt must exceed the largest fused width (80) so the library GEMM modules are also created, else the first long prompt pays ~0.7 s.

### Where a 507-row chunk goes (unitrace, 935-token prompt, GPU busy 1477 ms of 1593 ms TTFT)
| part | ms | share |
|---|---|---|
| library FP16 GEMM (oneMKL) | 730 | 49 % |
| Q4_K -> FP16 dequantisation | 345 | 23 % |
| other kernels (rope, norms, copies, ...) | 163 | 11 % |
| flash attention | 125 | 8.5 % |
| f32 -> f16 activation convert | 72 | 5 % |
| fused XMX (tail chunks, lm_head, GLU) | 41 | 3 % |

The library GEMM alone runs ~71 TFLOPS effective (56 GFLOP/token), close to the fp16 DPAS peak (~96), so it is not the problem. The loss is
the per-call dequantisation: 15.7 GB read + 31 GB written per chunk at 272 GB/s (60 % of 456 GB/s), about 172 ms per chunk, independent of chunk
rows. That is why throughput is ~600 tok/s at 1-4 chunks and why a larger chunk would help: the exported graph caps it at 511.
Long context: attention grows; 60k tokens runs at 264 tok/s.

## 4.3 Wide-batch GEMM micro-benchmark (`bench/wide_gemm_bench.cpp`, `bench/wide_gemm_sweep.py`)
Effective TFLOPS = 2*K*M*N / median time (15 reps), including dequantisation for the library path. Shapes from the real model
(K x M: 6656x19968 FFN up/gate, 19968x6656 FFN down, 6656x4096 attention). Q6_K is benchmarked at the same shapes for generality only: the
shape log shows every weight of this model is Q4_K.

Q4_K, 6656x19968 (TFLOPS):

| N | 8 | 16 | 32 | 64 | 80 | 96 | 128 | 192 | 256 | 512 | 1024 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| library (FP16 expansion + GEMM) | 10.4 | 19.8 | 29.9 | 28.9 | 26.6 | 16.3 | 21.5 | 31.4 | 38.7 | 55.7 | 67.5 |
| fused, default GRF | 10.4 | 19.7 | 29.9 | 28.8 | 26.6 | 29.5 | 29.0 | 28.8 | 28.7 | 28.6 | 28.2 |
| fused, Small GRF (128) | 10.3 | 19.7 | 21.4 | 7.8 | 8.9 | 9.8 | 7.8 | 7.8 | 7.7 | 7.6 | 7.4 |
| fused, Large GRF (256) | 8.9 | 18.5 | 29.8 | 29.1 | 26.3 | 29.6 | 29.0 | 28.8 | 28.8 | 28.5 | 28.1 |
| 32-col mul_mats, Large GRF | 8.9 | 18.4 | 29.8 | 30.4 | 27.1 | 30.5 | 30.5 | 30.5 | 30.3 | 30.1 | - |

Q6_K behaves the same at 7-13 % lower values (e.g. N=512 library 48.6, fused 26.7; N=1024 library 61.6). FFN down and attention shapes: fused 25 / 24 TFLOPS flat, library 57 / 53 at N=1024.

Findings:
- Small GRF is only right for N <= 16 (it matches Large GRF there and is better at N=8: 10.4 vs 8.9); from N=32 the 128-GRF tile spills and drops to 7-8 TFLOPS. This confirms the nc_wide choice (<= 16).
- The fused int8-DPAS kernel saturates at ~29 TFLOPS regardless of N. Splitting N into 32-column mul_mats (weights re-read ceil(N/32) times) with the Large GRF is within +5 %, and splitting with Small GRF is far worse (-25 %), so re-read traffic is not what limits it: the kernel is bound by its per-group dequant/scale ALU work and DPAS issue, not by weight bandwidth (a 64-column launch re-reads weights only N/64 times, at 29 TFLOPS that is < 50 GB/s).
- Crossover fused vs library: N = 80-190 (fused wins by up to 1.8x at N=96: 29.5 vs 16.3); N >= ~200 the library wins, reaching 2x at N=512.
- The library path **at the real chunk size 507 already runs 55 TFLOPS in the micro-benchmark; a fused kernel must beat that**, i.e. roughly double the current fused kernel, which a "minimal" change to tile width, GRF or N-splitting cannot do.

## 4.4 Hypotheses tested on the real model
| hypothesis | result | decision |
|---|---|---|
| Raise `GGML_SYCL_XMX_MAX_COLS` 80 -> 192/256 (fused for N=81..192) | 147-token prompt 440 -> 406 ms (-8 %); 262/509/1942-token prompts unchanged (their chunks are > 192 rows) | small win, only for 81-192-row chunks; not made the default (a long prompt gains nothing); available via the env var |
| Wide Q4_K dequant kernel (16-byte loads, 32-byte stores, 8 items/block, no barrier, bit-identical arithmetic) | 509 tokens 755 -> 879 ms (+16 %), 1942 tokens 3194 -> 3652 ms (+14 %) | rejected, code removed |
| Start-up warm-up | first-request TTFT 2975 -> 61 ms | adopted (`MUSE_WARMUP=1`) |

## 4.5 Feasibility of the 1000 tok/s target (from measured numbers)
- Per token 56 GFLOP; 1000 tok/s = 56 TFLOPS end to end. GEMM alone already delivers ~71 TFLOPS, but dequantisation (23 %), attention (8.5 %), convert (5 %) and other kernels (11 %) bring the end-to-end figure to ~36 TFLOPS (605 tok/s).
- Upper bounds for what is left: dequant at 85 % of bandwidth would save ~100 ms of 1593 (+7 %); eliminating the per-chunk dequant altogether (fused kernel at the library's 55-70 TFLOPS) or chunks of 1024 rows (library GEMM 67 TFLOPS, dequant amortised over twice the rows) would reach roughly 850-1000 tok/s. Both need either a new int8-DPAS wide kernel with about twice today's efficiency or re-exporting the graph with a larger `max_step_tokens`; neither is a minimal change. 2000 tok/s would need ~112 TFLOPS, above the fp16 peak (~96), so only int8 DPAS could reach it and I consider it unlikely without lower-precision activations.
- Not done in this round: chunk-size sweep (the chunk is fixed by the exported graph, the sweep was approximated by the N sweep above), integer-DPAS feasibility analysis (the existing fused kernel already uses int8 DPAS with Q8_1 activations; the open question is its ALU bound, not a missing instruction), prefix cache, Q6_K on the real model, GRF/spill counters (not obtainable from unitrace here; inferred from the Small-GRF cliff), accuracy re-test with sampling.

Reproduce: `bench/wide_gemm_sweep.py`, `prefill_bench.py` (needs patches 0004/0005), `prefill_plots.py`.

## 4.6 Sampling check at the new defaults (nc_wide=17, n_draft=15, MUSE_WARMUP=1)
Code prompt, 200 tokens, t=1.0 / top_p=0.95 / top_k=64, 3 runs each.
- plain decode: 24.82 / 24.77 / 24.77 tok/s (unchanged from greedy and from before nc_wide).
- DFlash n=15: 72.3 / 41.7 / 62.8 tok/s. Acceptance 14-24 % of proposed tokens; the spread is the random trajectory, not the kernels.
  Sampling is far below the greedy 99 tok/s on this prompt (the draft is not conditioned for sampled outputs), so for sampled workloads the gain is 1.7-2.9x, not 4x.
- Runs finished without error; no output-quality or KL check was done under sampling (that needs a distribution-level test, not run here).

# Round 5, Phase 1: lifting the 511-row chunk cap

**Cause.** The cap is the upper bound of the `[1, T]` token input of `forward` serialised in `model.ptn` (T <= 511). The runtime reads it as
`max_step_tokens` and uses it for (a) the scheduler's prefill budget (511 minus 4 decode rows = 507-row chunks), (b) the ring-cache `max_write`,
(c) the tap/embedding buffer capacity, and checks it in `TensorMeta::accepts_sizes` and in the DFlash pairing (`hidden_rows`). The ggml engine builds
graphs for the actual row count, so the bound is only a declared limit; nothing in the kernels depends on it.
**Re-export was not needed and not possible here** (15.7 GB per model copy, 8 GB free on /data). Instead `MUSE_MAX_STEP_TOKENS=<n>` (patch 0006)
overrides the bound at run time; weights, quantisation and the draft model file are untouched.

**Correctness.** Prefill last-row logits of 4 different ~1.7-2k-token prompts, chunk 1024/2048 vs 511: top-1 identical in 8/8, max |dlogit| <= 0.07,
KL <= 1.5e-5 (verify's own noise is 4e-4); top-5 *set* differs in 1 of 8 (a rank-5 near-tie, KL 3e-8). Greedy text with chunk 2048/4096 is byte-identical to 511;
with 1024 it diverges after ~40 tokens at a near-tie. KV/position consistency is covered by these logits (every chunk boundary feeds the next token's context);
sliding-window ring layers use `window + max_write - 1` slots and grow with the chunk (VRAM +20 MiB at 1024, see below).
No per-layer KV comparison was done.

**Prefill throughput (tok/s, warm, same process, median of 2; DFlash off / on):**
| prompt tokens | 511 | 1024 | 2048 | 4096 |
|---|---|---|---|---|
| 1,942 | 608 / 581 | 712 / 675 | **733 / 691** | 732 / 690 |
| 6,941 | 560 / 543 | 629 / 606 | **648 / 621** | 645 / 614 |
| 14,478 | 485 / 472 | 534 / 518 | **549 / 528** | 539 / 516 |
| 29,719 | 383 / 373 | 409 / 398 | **418 / 405** | 409 / out of memory |

Gain of 2048 over 511: +20 % / +16 % / +13 % / +9 % (DFlash off). It saturates at 2048: the library GEMM is already at its plateau and the per-chunk dequantisation
is amortised, while 4096 only adds VRAM (peak VRAM, DFlash on, 14.5k tokens: 20.2 / 20.3 / 20.8 / 21.9 GiB) and fails at 30k tokens with DFlash. The gain shrinks with context
because attention (not touched by chunking) grows. TTFT = tokens / throughput, e.g. 1,942 tokens 3.19 s -> 2.65 s.

**Decode / DFlash after a ~2k-token prefill** (4 prompts, 120 tokens, greedy, chunk 511 / 1024 / 2048): decode tok/s 98.3 / 96.9 / 97.0, 65.2 / 64.8 / 64.6, 60.2 / 57.7 / 57.5, 21.2 / 21.2 / 21.1;
accepted/proposed identical (109/240, 96/360, 94-95/390-405, 4/90). The small differences at the third prompt come from a different draft trajectory, not chunking.

**Decision.** Recommended: `MUSE_MAX_STEP_TOKENS=2048` (opt-in; the default stays at the package's 511 because a model re-export is the proper fix and the
override bypasses the package's declared bound). Not measured: GEMM/dequant counts per chunk size via unitrace (the earlier trace shows one dequant pass per call, so the count drops 4x from 511 to 2048).
Remaining: dequant 23 % of a 507-row chunk becomes ~6 % at 2048; the rest of the gap to 1000 tok/s is attention and elementwise kernels (see 4.2), so Phase 2 targets those, not the GEMM.
Raw data: `docs/data/xe2_round4/cs_*.jsonl`, `chunk_decode_acceptance.txt`; graphs `prefill_vs_chunk_size`, `before_vs_after_chunk`, `peak_vram_vs_chunk_size`; script `chunk_plots.py`.
Reproduce: `prefill_bench.py ... --env MUSE_MAX_STEP_TOKENS=2048` (patches 0004-0006).

## Round 5, Phase 2-3: what is left after the chunk change (GPU time, 6,941-token prompt, chunk 2048, unitrace)
| part | ms | share |
|---|---|---|
| library FP16 GEMM | 6153 | 60.3 % (= 63 TFLOPS effective, 56 GFLOP/token) |
| flash attention | 1597 | 15.7 % |
| other (swiglu 272, rms_norm 283, f32 copy 128, memcpy ...) | 1066 | 10.4 % |
| Q4_K -> FP16 dequantisation (1664 calls = 4 chunks x 416) | 730 | 7.2 % |
| f32 -> f16 activation convert | 614 | 6.0 % |
| fused XMX (lm_head, GLU tails) | 41 | 0.4 % |
(GPU busy 10.2 s of 10.74 s TTFT.)

**Phase 2 (dequant alone): deferred by measurement.** Dequant fell from 23 % to 7.2 % with the larger chunk. Reaching 100 % of the memory bandwidth (an unreachable bound, today ~60 %)
would save 0.27 s of 10.7 s = 2.5 %, and the only kernel rewrite tried (16-byte loads / 32-byte stores, Round 4) was 14-16 % slower. Not pursued. The activation convert (6 %) and the
elementwise group (10 %) are now of the same size; fusing the f32->f16 convert into the preceding norm/swiglu is the larger, still untested, item (<= 6 %).

**Phase 3 (integer DPAS): analysis only, no new benchmark.** Q4_K weights are w = d*sc_g*q - dmin*m_g with q in 0..15 and 6-bit scale/min per group of 32 along K. It decomposes exactly as
sum_k a_k w_k = sum_g [ d*sc_g * (sum q*a)_g - dmin*m_g * (sum a)_g ]: an int8 DPAS (K=32 per instruction) of q against the q8_1 activations plus a correction from the activation group sums.
That is what the existing fused kernel already does (W4 stored, A8 activations, exact apart from the q8_1 activation rounding that decode already accepts). Because the scale changes every 32 values of K, every DPAS
result must be converted to float and scaled before it is accumulated; the library GEMM cannot do that, and folding d*sc into int8 weights does not fit (63*15 = 945 > 127).
Measured: this kernel saturates at 29 TFLOPS for any N vs 55-67 for the FP16 library GEMM including the dequantisation, so the per-group convert/scale ALU work, not the DPAS rate,
is the limit. W4A4 would need 4-bit activations (a quality change, not tested). Conclusion: no exact integer path is expected to beat the FP16 library GEMM for prefill; decode (bandwidth-bound) keeps the fused kernel.
The raw int8 DPAS peak of the B60 was not measured here.

## Round 5, Phase 4: prefix cache (existing mechanism)
The runtime already has a prefix cache (`-prefix_cache_entries`, `-prefix_checkpoint_interval`, `-prefix_capture_slots`, `-prefix_checkpoint_prompt_end initial|every`) that snapshots session KV at checkpoints
and reuses the longest checkpoint that is a prefix of a new prompt. It had never been exercised in this project. Patch 0007 adds `MUSE_PROMPT_LIST=<file>:<file>` to the runner so several prompts run in one process
(sessions are closed after each request; leaving finished sessions open made unrelated requests 2x slower: 5.3 -> 10.3 s over six requests, so that is a harness pitfall, not a cache effect).

Setup: 3.6k-token base prompt A, chunk 2048, warm process, one run per cell (TTFT in ms, engine `prefill_ms`; hit % = shared fraction of prompt tokens; a hit can only start at a stored checkpoint):
| case | cache off | every prompt end, 4 entries | interval 1024, 4 slots | interval 512, 8 slots | interval 256, 4 slots |
|---|---|---|---|---|---|
| first request (stores) | 4975 | 4990 | 5310 | 5938 | 7638 |
| unrelated prompt (0 %) | 5435 | 6717 | 7010 | 8085 | 8763 |
| 50 % shared | 5332 | 3039 | 3277 | 3858 | 4555 |
| 90 % shared | 5048 | 956 | 1022 | 1072 | 4105 |
| 99 % shared | 5032 | 219 | 998 | 172 | 1064 |
| history + ~100 new tokens (97 %) | 5267 | 458 | 1086 | 437 | 539 |
| turn 2 = history + 100 tokens | - | 504 | 1229 | 487 | - |
| identical prompt resubmitted (100 %) | - | 50 | 1218 | 480 | - |

Reading: this is cache-hit speed-up, not kernel speed-up (the 0 % row shows the pure prefill is unchanged or slower). Conversation-style traffic (system prompt + tools + history + new turn, 97-100 % shared) falls from ~5 s to
0.05-0.5 s TTFT with `prompt_end=every`, the best configuration here; partial hits (50 %, 90 %) are limited by checkpoint granularity (every-mode only stores whole prompt ends, so 50 % saves 43 %,
90 % saves 81 % via the earlier request's end). Cost of a miss: +1.3 s (+24 %) with `every`, +1.6-3.3 s with periodic checkpoints; interval 256 is clearly too expensive. Peak VRAM with the cache and the
number of sessions was not measured (each entry is a full KV snapshot). Only text prompts and one run per cell, so differences below ~10 % are not significant.
Recommendation for Claude Code / agent traffic: `-prefix_cache_entries 4 -prefix_checkpoint_prompt_end every`.
Graph: `prefix_cache_hit_vs_ttft`; data: `docs/data/xe2_round4/prefix_cache.json`.

## Round 5, Phase 5: why sampled DFlash accepts only 14-24 % (code reading, not a new measurement)
`speculative_executor.cpp` documents the rule: drafts are **greedy** (the drafter proposes its argmax chain) and a draft token is accepted when **the target's own seeded draw at that position equals it**
(`samples_by_position`: the draw depends only on the session seed and the position, so the output is identical to plain sampled decoding with the same seed and the distribution is untouched).
Expected acceptance of a token is therefore p_target(draft token) after temperature 1.0 / top_k 64 / top_p 0.95, not min(1, p/q) with residual resampling. On text where the target's top token holds 20-30 % of the mass
(code comments, prose) that gives exactly the observed 14-24 %; for greedy decoding the same token is accepted whenever it is the argmax, hence 50-80 %. So the low rate is a property of the scheme and the data (high-entropy
distributions), not an implementation bug, and no change to the target distribution is involved.
Not done: a distribution-level measurement (log p_target(draft token) at verify and compare with the measured acceptance), and any alternative acceptance rule. Standard rejection sampling with a *sampled* draft would raise acceptance to
sum_x min(p, q) but needs the draft distribution q, changes the seed-to-output mapping, and is a re-implementation, which is out of scope.

### Prefix-cache VRAM (7 requests of ~3.6k tokens, chunk 2048, `packaging/xpu/prefix_cache_vram.py`)
| config | peak VRAM (GiB) |
|---|---|
| cache off | 16.68 |
| cache on (every prompt end, 4 entries) | 17.32 (+0.64) |
| cache on + DFlash | 20.74 |
| cache on, `-max_session_tokens` 32768 instead of 8192 | 17.32 (same; the cost follows the stored tokens, not the cap) |
All 7 requests completed in each run. Four snapshots of 3.6k tokens cost 0.64 GiB, so ~45 KB per cached token; a full 32k-token snapshot would be ~1.4 GiB. Fits 24 GiB with DFlash.
Measured with one prompt length only; the per-token figure is derived from it.

## Round 5, Phase 5 (measured): the sampled-DFlash acceptance is exactly the target's probability of the draft token
Patch 0008 (`SAMPLE_DIAG=1`) computes, at every tested verify row, the target probability of the proposed token under the session's sampling (temperature 1.0, top-k 64, top-p 0.95; before `sample()` can overwrite
the logits). Tested rows are exactly the Bernoulli trials of the accept rule (the draw at that position equals the draft token); rows after the first mismatch are never tested.
n_draft=15, 200 tokens, one run per prompt (the diagnostic counters also include the 8-token warm-up request, a few rows):

| prompt | accepted / tested rows (measured) | mean p_target(draft token) | mean top-1 p (ceiling for an argmax draft) | draft == target argmax | committed tokens / verify: sampled vs greedy | tok/s sampled vs greedy |
|---|---|---|---|---|---|---|
| code | 160 / 199 = 0.80 | 0.79 | 0.89 | 82 % | 5.1 vs 4.8 | 71 vs 70 |
| JSON | 124 / 210 = 0.59 | 0.59 | 0.72 | 70 % | 2.4 vs 7.9 | 34 vs 111 |
| math | 48 / 64 = 0.75 | 0.77 | 0.89 | 80 % | 4.0 vs 7.4 | 56 vs 108 |
| prose | 67 / 125 = 0.54 | 0.58 | 0.83 | 60 % | 2.2 vs 2.2 | 31 vs 33 |
(tested rows = accepted + rejections, with rejections <= verifies, so "tested" is approximate to within a few rows; mean probabilities from the diagnostic.)

Findings:
1. **Not an implementation bug.** Per tested position the measured acceptance equals the mean target probability of the draft token (0.80/0.79, 0.59/0.59, 0.75/0.77, 0.54/0.58). The scheme is exact: the target's seeded draw is untouched.
2. **The "14-24 %" was a misleading ratio.** accepted/proposed divides by all 15 proposed tokens although tokens after the first mismatch are never tested; the per-position acceptance is 54-80 %. The meaningful quantities are committed tokens per verify and tok/s.
3. **Where sampling really costs speed.** Code and prose are as fast sampled as greedy (code 71 vs 70, prose 31 vs 33 tok/s). JSON and math lose 2-3x because under greedy the draft predicts long deterministic stretches
   (7-8 committed tokens/verify) while under t=1.0 a rare draw anywhere ends the chain (2-4).
4. **Model-specific headroom.** A draft that always proposed the target's argmax would be accepted with the mean top-1 probability (0.72-0.89); today's draft token equals that argmax only 60-82 % of the time, so a better draft (or a draft trained on sampled
   target outputs, out of scope here) has 10-25 points of per-position acceptance to gain, most on prose (0.58 vs 0.83) and JSON (0.59 vs 0.72). The rest (the gap between top-1 probability and 1) is intrinsic target entropy that no greedy draft can remove.
5. Standard rejection sampling with a sampled draft would accept with sum_x min(p, q) instead of p(draft token) and could be higher, but it changes the seed-to-output mapping and needs draft probabilities; not implemented.
Reproduce: `SAMPLE_DIAG=1 ... -temperature 1.0 -top_p 0.95 -top_k 64 -dflash -dflash_stats` (patch 0008). One run per cell; the sampled trajectories are random, so each row has a few percent of noise.

## Round 5: shared f32 -> f16 activation conversion (patch 0009, adopted)
The library-GEMM route converted the f32 activations to f16 for every matmul (1664 calls, 6 % of GPU time at 7k tokens), although Q/K/V and gate/up read the same tensor. A single-slot cache keyed by
(tensor, data pointer, size, graph-run epoch) now reuses the previous conversion; it is used only for the prefill-size route (>= 1 M elements), so decode and verify are unchanged. `GGML_SYCL_CVT_CACHE=0` disables it.
- Correctness: prefill logits dump of a 1,659-token prompt is **bit-identical** (same md5) with the cache on and off.
- Speed (chunk 2048, plain, warm, 3 runs each, spread < 0.5 %): 1,942 tokens 2637 -> 2583 ms (-2.0 %), 6,941 tokens 10637 -> 10520 ms (-1.1 %); peak VRAM unchanged (+ one activation-sized buffer, max ~80 MB).
- The saving is below the 3 % estimate: not every shared input is adjacent in the graph, and the single slot catches only back-to-back reuse.
Data: `docs/data/xe2_round4/pf_cvt_{off,on}.jsonl`. The patch also carries the earlier undocumented diagnostic knobs (`GGML_SYCL_SHAPE_LOG`, `GGML_SYCL_XMX_GRF`).

## Round 5: attention (flash-attn via oneMKL GEMMs, `fattn-mkl.cpp`) - measured breakdown, one failed knob
At chunk 2048, 6,941 tokens, the `mkl_fa_*` kernels are 1597 ms (15.7 % of GPU time); of that 1341 ms (84 %) is `mkl_fa_online_softmax_chunk` (1456 launches, 0.92 ms each),
157 ms `normalize_head`, 50 ms `pack_q`. The Q*K^T and P*V GEMMs of the attention are oneMKL calls counted in the "library GEMM" bucket, so the true attention share is higher than 15.7 %
(not separated here). The softmax kernel reads the f32 scores twice (max pass, exp pass) and the f16 mask twice per element, and writes f16 probabilities.

**Failed hypothesis: query-tile size** (`GGML_SYCL_MKL_FA_Q_TILE`, default 8192 rows = one tile), so that the score buffer fits the cache. Median TTFT in ms (plain, chunk 2048):
| tile | 1,942 tok | 6,941 tok | 14,478 tok |
|---|---|---|---|
| 64 | 3402 | 14415 | 42399 |
| 128 | 2747 | 11105 | 28600 |
| 256 | 2617 | 10360 | 26253 |
| 8192 (default) | 2593 | 10545 | 25963 |
256 is -1.8 % at 7k but +0.9 % at 2k and +1.1 % at 14k; smaller tiles lose to launch overhead. No setting wins across lengths -> default kept.

**Remaining attention lever (not implemented, estimate):** the kernel computes the full rectangle of every (query tile x KV chunk) and applies the mask; it never skips masked tiles. For causal prefill at chunk 2048 the fully masked
part is about 20 % of the score elements over a 7k-token prompt (geometry: half of each diagonal 2048x2048 block over the total area), more for sliding-window layers (window sizes not read out here). Skipping needs the tile's key range from the caller
(a host-side hint with the causal/window structure; the mask itself lives on the device and reading it would synchronise), i.e. an op-level change, so I stopped here. The 20 % is a geometric estimate, not a measurement.

## Round 5 summary: final configuration, before vs after (warm, same process, median of 3; 1 run at 16k)
"Before" = the package's chunk (511 rows), no activation-convert cache; "after" = `MUSE_MAX_STEP_TOKENS=2048` + convert cache (default on). Both with the start-up warm-up for the warm numbers.
| prompt tokens | plain before -> after (tok/s) | DFlash before -> after (tok/s) | peak VRAM after plain / DFlash (GiB) |
|---|---|---|---|
| 509 | 674 -> 676 (x1.00) | 644 -> 658 (x1.02) | 15.9 / 19.0 |
| 1,942 | 609 -> 751 (x1.23) | 582 -> 711 (x1.22) | 16.2 / 19.6 |
| 6,941 | 561 -> 658 (x1.17) | 542 -> 633 (x1.17) | 16.7 / 20.0 |
| 14,478 | 485 -> 556 (x1.15) | 471 -> 534 (x1.13) | 17.4 / 20.8 |
TTFT: 1,942 tokens 3.19 s -> 2.59 s; 6,941 tokens 12.4 s -> 10.5 s. A 509-token prompt does not gain (it is a single chunk of 507 + 2 rows in both).
The first request of a process: 2975 ms -> 61 ms (16-token prompt) with the start-up warm-up; follow-up turns of a conversation 5 s -> 0.05-0.5 s with the prefix cache (separate from the table above).
**Decode unchanged** (code prompt, greedy, 200 tokens, 3 runs): plain 24.59-24.61, DFlash n=15 69.17-69.27 tok/s; plain with each knob switched off separately: 24.58-24.70 (default, chunk 2048, no convert cache, no warm-up), i.e. no effect beyond run-to-run noise (+-0.3 %).
Target of 1000 tok/s **not reached**: best measured 751 tok/s at 2k tokens, falling to 556 at 14k because attention grows with context; the 2000 tok/s target exceeds the fp16 peak (see 4.5).
Recommended settings: `MUSE_WARMUP=1 MUSE_MAX_STEP_TOKENS=2048 -prefix_cache_entries 4 -prefix_checkpoint_prompt_end every`.

## Round 5: mask-aware flash attention (patches executorch/0010 + ggml/0010, adopted)

**What.** Prefill attention (`fattn-mkl.cpp`: oneMKL GEMMs per KV chunk and query tile) used to multiply every query tile with every cached key and rely on the additive mask. The host already fills that mask every step (off-graph upload `kv_cache.mask.w<window>`), so it now also records, per query row, the first and one-past-last attended key (`OffGraphUploads::Group::ranges`, pointer in FA `op_params[8..9]`, window in `op_params[10]`). For each (KV chunk, query tile) the kernel takes the hull of the rows' ranges, skips empty tiles and runs both GEMMs and the softmax only on the key sub-range (rounded outwards to 128 keys). Used only when `n_query_rows >= 256` and `n_kv >= 3072`: decode, DFlash verify and short prompts take the old path untouched. Knobs: `GGML_SYCL_FA_SKIP=0` (off), `_SKIP_TILE` (default 512), `_SKIP_MIN_KV`, `_SKIP_ALIGN` (128), `_SKIP_GLOBAL=0` (sliding layers only), `GGML_SYCL_FA_STATS=1` (tiles, skipped tiles, K/V operand bytes, synchronised attention time per layer class), `GGML_SYCL_FA_SKIP_VERIFY=1` (device-side check that no attended mask entry lies outside the run range; `_SKIP_BREAK=<n>` deliberately shrinks the range to prove the check fires).

**Speed** (plain prefill, warm, chunk 2048, median of 2; A = old default tile 8192 no skip, B = tile 512 no skip, C = tile 512 with skip; raw data `data/xe2_round4/attn_scaling_*.jsonl`):

| prompt tokens | A tok/s (TTFT) | B tok/s | C tok/s (TTFT) | C/B | C/A | peak VRAM C |
|---|---|---|---|---|---|---|
| 1,942 | 754 (2.6 s) | 762 | 749 (2.6 s) | gate off: path unchanged (noise) | x0.99 | 16.2 GiB |
| 3,694 | 714 (5.2 s) | 725 | 730 (5.1 s) | x1.01 | x1.02 | 16.7 |
| 6,941 | 660 (10.5 s) | 669 | 719 (9.7 s) | x1.07 | x1.09 | 16.7 |
| 14,478 | 560 (25.9 s) | 554 | 675 (21.4 s) | x1.22 | x1.21 | 17.3 |
| 29,719 | 425 (69.9 s) | 411 | 595 (50.0 s) | x1.45 | x1.40 | 18.6 |
| 60,756 | 282 (215 s) | 267 | 475 (128 s) | x1.78 | x1.68 | 21.2 |

DFlash prefill (same build): 6,941 tokens 10.2 s, 29,719 tokens 52.5 s (peak 20.0 / 22.1 GiB). Decode is untouched (the path needs >= 256 query rows).

**Where the time goes** (`GGML_SYCL_FA_STATS`, synchronised, so the absolute times are inflated; `attn_fa_stats.txt`). 14,478 tokens: sliding layers 8.1 s -> 3.4 s (27.7 % of tiles skipped, K/V operand bytes 159 -> 48 GB = 31 %); global layers 2.57 -> 2.34 s (7 % skipped, 88 % of bytes). 29,719 tokens: sliding 30.2 s -> 7.1 s (52 % of tiles skipped, 17.5 % of the bytes), global 9.4 -> 9.1 s. Global layers gain little because causal skipping removes only the upper triangle inside the current chunk; sliding layers are where the window pays. The long-context gain is therefore the sliding-window layers (39 of 52).

**Failed / refined hypotheses.**
1. First version without alignment: global layers got *slower* (9.4 -> 14.5 s at 30k) because 512-row tiles with unaligned key sub-ranges ran slow GEMM shapes and every tile re-ran softmax setup. Rounding the key range outwards to 128 (extra keys stay masked) fixed it: global 14.5 -> 9.1 s at 30k, sliding 10.5 -> 7.1 s. Alignment 1 / 128 / 256: 24.3 / 21.5 / 21.7 s TTFT at 14.5k.
2. Per-layer-class dispatch (skip only sliding layers, `GGML_SYCL_FA_SKIP_GLOBAL=0`): 21.8 s vs 21.5 s at 14.5k, i.e. no gain once alignment is in, so one setting for both classes is kept.
3. Query tile (TTFT s, skip on, 128 alignment; `attn_tile_sweep.txt`): 14.5k tokens 64: 32.0, 128: 24.4, 256: 21.8, **512: 21.6**, 1024: 22.1, 2048: 22.8; 29.7k tokens 64: 81.2, 128: 58.6, 256: 51.0, **512: 50.4**, 1024: 51.4, 2048: 52.2. Sliding and global layers have the same optimum (512), so no per-class tile.
4. A sliding-window-specific kernel was not written: the sub-range GEMM already omits the unneeded K/V loads (bytes column above), and tile 512 is where launch overhead and skip granularity balance. No large reimplementation.

**Correctness** (greedy, 8 requests of 0.3-8.2k tokens through the prefix cache with prompt-end checkpoints, 24 steps each, `packaging/xpu/compare_requests.py`; every row compared up to the first divergence):
- Run-to-run determinism: B vs B bit-identical (216/216 rows).
- **Skip is not bit-identical** to the same tile without skip (C vs B): 0/216 rows bitwise equal, top-1 agree 215/216, KL mean 3.3e-4 (max 1.8e-2), max |dlogit| 2.8 on a near-tie row; greedy text identical for all requests. The cause is summation order: the GEMMs run over fewer/different K lengths and the softmax over fewer entries, while the dropped terms are exactly zero. The skipped keys are provably masked: `GGML_SYCL_FA_SKIP_VERIFY=1` found 0 attended mask entries outside the run range over the whole request list (with `_SKIP_BREAK=64` it reports >1e9, so the check works).
- Tile-size effect alone (A vs B, both without skip): KL mean 3.2e-4, top-1 193/195. The skip error (3.3e-4) is the same size as the tile-size change, i.e. at the level of fp16 summation-order noise; C vs A (total change): KL 2.0e-4, top-1 194/195.
- Covered by that run: multi-chunk prefill (all prompts > 2048), prompts of different lengths (window / chunk / tile boundaries fall at different offsets), restore from a prefix-cache checkpoint (request 2 shares 35k characters with request 1, last request repeats request 1), transition to decode (24 greedy steps per request), graph reuse across different shapes in one process (ranges are refilled with the mask on every step and the verify counter saw no stale range).
- DFlash: the verify path is untouched by the change (n_query_rows < 256). In the last request of the list (the 8k prompt repeated), DFlash text differs from plain text at the *same* attention setting (dfB != plainB, dfC != plainC: a near-tie at a 16-row verify shape vs a 1-row decode, as seen in earlier rounds), and dfC happens to equal the tile-8192 plain run. The difference is therefore DFlash-vs-plain, not skip-related; each configuration is deterministic. A per-row DFlash logit comparison was not done.

**Prefix cache + mask-aware attention** (~10.7k-token prompts, chunk 2048, checkpoints at prompt end; TTFT s, B = no skip / C = skip; `attn_prefix_cache_12k.txt`): first request (nothing cached) 17.1 / 15.0; 50 % shared prefix 13.5 / 10.4; 90 % 3.9 / 3.3; 99 % 0.57 / 0.53; unrelated 11k prompt after the cache is full 33.9 / 22.9; identical prompt 0.067 / 0.069. Cache hits shorten attention work; the skip makes the remaining (suffix) part cheaper at long contexts and never touches the cached prefix (verify counter 0).

**Integer DPAS, raw upper bound** (`bench/int8_vs_fp16_gemm.cpp`, oneMKL, 19968x6656 weight, no dequantisation, no scales): FP16 (f32 accumulate) 85-92 TFLOPS vs INT8 (s32) 169-178 TOPS for N >= 256 (x1.9; N=64: 39.6 vs 65.6). The engine's FP16 library path including Q4_K dequantisation reaches 55-67 TFLOPS, the fused int8 ESIMD kernel 29. So the hardware does offer ~2x for integer GEMM, but a Q4_K weight has per-32-element scales and mins, which a plain integer GEMM cannot apply; a W4A8 path would need either per-group GEMMs (K=32 slices, far from this shape) or re-quantising the weights to a per-row-scale format (a quality change, not done). The micro-benchmark therefore bounds the best case at roughly 2x on the 60 % of prefill that is GEMM (~1.4x total) before any scale/correction cost; not implemented in the engine.

**Graphs** (`img/xe2_round4/`): `attn_latency_vs_context`, `attn_sliding_vs_global`, `attn_skip_ratio`, `attn_prefill_vs_context`, `attn_prefix_cache_hit_vs_ttft`, `attn_speedup`, `attn_tile_sweep`, `int8_vs_fp16_gemm` (PNG + SVG). Reproduce: `packaging/xpu/prefill_bench.py ... --env MUSE_MAX_STEP_TOKENS=2048` (C) with `--env GGML_SYCL_FA_SKIP=0` (B) and `GGML_SYCL_FA_SKIP=0 GGML_SYCL_MKL_FA_Q_TILE=8192` (A); stats: `GGML_SYCL_FA_STATS=1`; plots: `packaging/xpu/attn_plots.py`.

## Round 5: how far is the in-engine FP16 GEMM from the raw library GEMM?

Prefill GEMM shapes of this model (`GGML_SYCL_SHAPE_LOG=1`, Q4_K, K x M): 6656x19968, 19968x6656, 6656x4096, 4096x6656, 6656x256 (N = chunk rows, e.g. 1659). Raw oneMKL FP16 GEMM on these shapes (`bench/int8_vs_fp16_gemm.cpp`, engine layout A^T*B, N=1659): 81 / 85 / 86 / 77 TFLOPS for the four large shapes, 24 TFLOPS for the 256-row one (1 % of the FLOPs). The engine's GEMM kernels measured 55-67 TFLOPS in unitrace, so at most about 20-25 % of the 60 % GEMM share (roughly 10-15 % of prefill) is left between "library kernel as measured in the engine" and "raw library at the same shape"; the plausible causes are weights that are dequantised into a fresh buffer right before each GEMM (cold cache, extra traffic) and the activation conversion. Not pursued: it would need a different dequant/GEMM schedule, and the integer path is blocked by the Q4_K scales (see above). This, not attention, is the remaining Prefill bottleneck.

**Correction (same section).** The raw library GEMM depends strongly on N: at N=402 it reaches only 71 / 61 / 54 TFLOPS (6656x19968-class shapes, 19968x6656, 4096x6656), at N=1659 85 / 86 / 81, at N=2048 92 / 90 / 86. The 6,941-token prompt runs chunks of 2048 + 2048 + 2048 + 797 rows and the unitrace average (55-67 TFLOPS) mixes these, so most of the apparent "engine vs raw" gap is the library's own N-dependence (last, short chunk), not an engine defect. Likely remaining gain from the GEMM schedule is therefore small (a few percent); a prompt length that is a multiple of the chunk size would run closer to 85-90 TFLOPS. An uneven chunk split (e.g. 1735 x 4 instead of 2048 x 3 + 797) is the one cheap idea left; not measured.

**Even chunk split (measured, failed).** 6,941 tokens, plain, warm, median of 3: chunk 2044 (2048,2048,2048,797 rows) 9.58 s = 724 tok/s; chunk 1736 (4 near-equal chunks, `MUSE_MAX_STEP_TOKENS=1740`) 9.82 s = 707 tok/s (-2.4 %). Smaller GEMMs cost more than the short last chunk does; the chunk of 2048 stays. Data: `data/xe2_round4/chunk_even_*.jsonl`.

# Experiment: W4A8 integer DPAS with the Q4_K weights kept (branch `experimental-w4a8`, tag `stable-fp16-prefill-ac6cf06` = last stable FP16 state)

Phase 1 (decomposition, CPU reference) and Phase 2 (minimal kernel, micro-benchmark) only. No model conversion or re-export; no weight was re-quantised (`weights_unchanged: true` in every run: the Q4_K bytes are compared before and after).

## Phase 1: exact integer decomposition of Q4_K x Q8_K-style activations

A Q4_K super-block (256 weights, 8 sub-blocks of 32) is `w = d*sc_j*q - dmin*m_j` (q 0..15, sc_j and m_j 6 bit). With activations quantised per 256 values (`y` int8, scale `dy`, sub-block sums `bsum_j`):
`sum_k w*dy*y = dy * ( d * sum_j sc_j (q.y)_j - dmin * sum_j m_j * bsum_j )` - exact, no approximation besides the activation rounding.
DPAS is s8 x s8 -> s32 and `sc_j*q` reaches 945, so `sc_j = 8*a_j + b_j` (3 bit parts): `sum_j sc_j (q.y)_j = 8 * sum_j (a_j q).y_j + sum_j (b_j q).y_j`, with `a_j q`, `b_j q` <= 105 (int8, exact). Both sums run as DPAS accumulator chains without ALU work between the DPAS of a super-block; the min term is one more DPAS with K = 8 (`m_j` against `bsum_j = 64*h + l`, two int8 parts). Per super-block and 8 columns x 16 rows: 16 + 2 DPAS and the correction `S = 8*accHi + accLo; M = 64*mh + ml; out += dy*(d*S - dmin*M)`. The weights stay 4 bit in memory (reversible repack: nibbles in DPAS B order, 6 bit scales and mins as bytes, d, dmin; 8 % larger than Q4_K) and are expanded to the two int8 planes in registers once per weight tile and reused for all activation blocks. 4 bit weights cannot be fed to the int8 DPAS directly in this scheme (the scales have to be applied); they are widened to int8 in registers.
CPU reference (`bench/w4a8_dpas_bench.cpp`, `cpu_ref`): in double precision (R1) dequantised weights x fp32 activations, (R2) dequantised weights x dequantised int8 activations, (R3) the integer scheme above. R3 equals R2 to a relative RMSE of 2.5e-8 (float rounding only): **the decomposition is exact**. The GPU kernel equals R3 to 1.1e-7.

## Phase 2: measured, Q4_K 6656 x 19968 (the FFN shape of the model; weight values synthetic, Gaussian quantised by ggml; shape real), warm, median of 15, Arc Pro B60

Total time includes activation quantisation (scale, int8, sub-block sums), weight unpack, integer DPAS, int32 accumulation, scale/min correction and the float output; reading fp32 activations from VRAM. Baselines are the engine's own paths measured with `bench/wide_gemm_bench` (dequantisation and conversion included).

| N | library: Q4_K -> FP16 -> oneMKL | fused FP16 dequant-GEMM (existing) | W4A8 integer DPAS (total) | of which activation quantisation | W4A8 vs library |
|---|---|---|---|---|---|
| 128 | 1.71 ms (19.9 TFLOPS) | 1.18 ms (28.9) | **0.76 ms (44.7)** | 0.06 ms | x2.25 faster |
| 512 | **2.44 ms (55.7)** | 4.78 ms (28.5) | 3.06 ms (44.5) | 0.20 ms | x0.80 |
| 1024 | **4.03 ms (67.6)** | 9.66 ms (28.2) | 6.32 ms (43.1) | 0.54 ms | x0.64 |
| 2048 | **7.54 ms (72.2)** | 19.86 ms (27.4) | 12.81 ms (42.5) | 1.06 ms | x0.59 |

Accuracy of this kernel (Gaussian x 20 activations with outlier channels x12, 64 sampled rows, versus fp32 activations and dequantised weights): relative RMSE 1.4e-2, cosine 0.9999, max |err| 0.36. This is the activation-rounding error of per-256-block int8 and is **not yet the model-activation evaluation requested in Phase 3** (synthetic activations only; do not read it as a quality result).
Settings: 4 column blocks (32 columns) per thread, 256-GRF mode, launches of 512 columns (activation slice stays in L2; one launch of 2048 columns drops to 37 TFLOPS). Column-block sweep (1/2/3/4/5/6/8): 4 is best (`w4a8_dpas_nb_sweep.jsonl`).

**Ceiling.** Removing the nibble extraction and the scale multiplies (ablation, wrong results) gives only 53 TFLOPS at N=2048 (46 at N=512), so the weight-unpack ALU is *not* the main limit. The structure itself is: 18 int8 DPAS per 8 sub-blocks (the two planes cost 2x the DPAS count), activation loads and the correction. A pure DPAS bound would be 175 TOPS x 8/18 = 78 TFLOPS, the library already reaches 72 including dequantisation. So even a perfectly scheduled version of this decomposition could not be more than ~8 % faster than the library at N=2048.

**Conclusion of Phase 2 (measured).** Integer DPAS with the unchanged Q4_K weights is feasible and exact, and it is the fastest path for narrow N (N=128: 2.25x over the library, 1.5x over the fused FP16 kernel; both current paths are weak at N = 81-256), but for the prefill chunk sizes that dominate (N >= 512) it is 20-40 % *slower* than the library GEMM, and its ceiling is close to the library. Phase 4 (applying it to the model) is **not recommended**: the only winning range (N 81-256) is the tail chunk of a prompt, a few percent of prefill time. Remaining ideas, none tried: FP16 DPAS with exact integer operands (`sc*q` fits fp16; same DPAS count as the library), 4-bit DPAS operands (precision and rate on Xe2 not verified), or fusing dequantisation into the oneMKL call (not possible with the library).
Graph: `img/xe2_w4a8/w4a8_vs_fp16_paths.{png,svg}`. Reproduce: `icpx -fsycl -O2 -std=c++17 bench/w4a8_dpas_bench.cpp -I<llama.cpp>/ggml/include -L<ggml-base dir> -lggml-base`, then `W4A8_COLS_PER_LAUNCH=512 w4a8_dpas_bench 1 6656 19968 128,512,1024,2048 4 15 64` (`-DABL_NO_UNPACK` for the ablation); baselines `wide_gemm_bench <backend dir> SYCL1 q4_K 6656 19968 0 128,512,1024,2048` (with `GGML_SYCL_XMX_MAX_COLS=4096` for the fused kernel). Raw data: `data/xe2_w4a8/`.

# Experiment: W4A8 with re-quantised weights (branch `experimental-w4a8-requant`, stable tag `stable-main-c3e3597`)

Goal: use the integer DPAS rate (175 TOPS int8 vs 91 TFLOPS fp16 measured on the library) by choosing a weight format that needs no per-32 scale work. **Result: the GEMM can be made 1.2-1.8x faster than the FP16 library path, but every re-quantised format fails the quality limit (mean KL 0.001) by 20-90x, so nothing was integrated into the engine, and `main` is unchanged.**

**Source weights.** Only the model's Q4_K export is available here (no BF16/FP16 checkpoint of Muse Glimmer 1.5 on this machine), so all weights below are the Q4_K weights dequantised and re-quantised: the error includes the double-quantisation step and is measured against the *current* model (reference = 0). A direct quantisation of the original weights is not possible here and is untested; it would change the model rather than approximate it (its own error against the original is unknown), so it cannot be judged with a KL-against-current criterion anyway.
**Real data.** `GGML_SYCL_DUMP_MATMUL` (patch ggml/0011) takes a layer's real Q4_K weight bytes, f32 activations and the engine's own output out of a running prefill; the dequantised weights reproduce the engine's output to 8.8e-5 (relative, fp16 rounding), so the layout and the dequantisation are right. Micro-benchmarks use the layer-0 FFN up matrix (6656 x 19968) and its 402 real activation columns (activation abs max 60 at std 1.4: strong outliers).

## Kernel: `bench/w4a8_requant_bench.cpp` (+ `w4a8_requant.py` for quantisation, repacking and metrics)
Weights u (0..15 unsigned nibbles, DPAS B order) with scale s and zero point z per row or per group of 32 x FG values: `out = sum_g s_g * dy * (sum u*y - z_g * sum y)`. One s8 DPAS per 32 K, int32 accumulation, correction only per group (or once per row). The first version (1 weight tile per thread, 4 column blocks) reached 49 TFLOPS at N=512 and was bound by L2 traffic of the activation blocks, not by ALU: 17 GB of A loads in 9.6 ms. Letting a thread own 4 weight tiles (rows) quarters the activation traffic: **TR=4 weight tiles x NB=2 column blocks: 120 TFLOPS in the GEMM, 6.3 ms total at N=2048 (87 TFLOPS end to end)**. TR=4/NB=3 was faster (5.7 ms) but fails to link in the JIT (register pressure, "Internal linker error"), so not used. Accuracy of the kernel itself: matches the numpy integer reference to 1e-7.

## Phase 2 (measured, real layer-0 FFN up, 6656 x 19968, total time incl. activation quantisation, warm, median of 7)
| N | FP16 library (current) | exact W4A8 on Q4_K (previous experiment) | per-row, per-token act | per-row, block act | group 256 | group 128 | group 64 | group 32 |
|---|---|---|---|---|---|---|---|---|
| 128 | 1.71 ms | 0.76 | 0.51 | 0.56 | 0.64 | 0.91 | 0.96 | 1.23 |
| 512 | 2.44 | 3.06 | **1.48** | 1.76 | 2.07 | 3.17 | 3.28 | 4.45 |
| 1024 | 4.03 | 6.32 | **3.12** | 3.66 | 4.27 | 6.49 | 6.71 | 9.03 |
| 2048 | 7.54 | 12.81 | **6.31** | 7.41 | 8.57 | 12.98 | 13.47 | 18.22 |
Speed-up over the library at N=2048: per-row + per-token activations x1.19, per-row + block activations x1.02, group 256 x0.88, group <= 128 x0.4-0.6. Group-wise scales need a float flush every group, which is what costs the time. Only the per-row family is competitive, and it is the least accurate.

## Phase 3/5: quality, measured in the real engine with fake quantisation (`GGML_SYCL_FAKEQ_*`, patch ggml/0011)
The operands of every prefill library GEMM (>80 columns, all Q4_K weights, 52 layers, all matrix classes) are quantised and dequantised in place, so the engine's own graph, KV cache and decode path are used; decode itself keeps the exact Q4_K path (this is "W4A8 for prefill only"). Test set: 20 prompts of ~1.6-2.2k tokens (6 code files, 4 JSON, 4 arithmetic word problems, 6 prose), greedy, 16 steps each; the logit row after the prefill (row 0) and the decode rows are compared with the unquantised run while the greedy contexts are identical (so a divergence is not mixed into the error). 182-284 rows per variant (`packaging/xpu/qe_compare.py`, `w4a8/qe_all.sh`).

| variant | mean KL (all rows) | KL of the prefill row | top-1 agreement | meets KL<=0.001 / top-1>=99 % |
|---|---|---|---|---|
| activations only, int8 per 256 values (weights exact) | 1.9e-3 | 5.7e-3 | 98.9 % | no (close) |
| activations only, int8 per token | 2.2e-2 | 7.3e-2 | 93.7 % | no |
| weights per row symmetric | 9.1e-2 | 0.49 | 92.3 % | no |
| weights per row asymmetric | 5.4e-2 | 0.27 | 90.5 % | no |
| per row asymmetric + per-token activations (fastest, x1.19) | 6.6e-2 | 0.34 | 90.3 % | no |
| weights group 256 asym | 3.1e-2 | 0.13 | 96.6 % | no |
| group 128 asym | 2.3e-2 | 8.9e-2 | 96.8 % | no |
| group 64 asym | 1.9e-2 | 8.4e-2 | 96.6 % | no |
| group 32 asym (+ block activations: 1.6e-2) | 1.8e-2 | 7.5e-2 | 93.9 % | no |
Even the finest re-quantisation (group 32, which has the same group size as Q4_K) costs KL 1.8e-2: Q4_K's 6-bit per-32 scale and min put each group on its own grid, and a new asymmetric 4-bit grid fitted to the already quantised values does not reproduce it (the double-quantisation error). Matrix-class sensitivity (only one class re-quantised, group 64 / per row): K/V projections 8.4e-3 / 2.1e-2, Q-like 2.5e-3 / 5.9e-3, O 5.9e-3 / 1.7e-2, FFN up+gate 5.7e-3 / 1.9e-2, FFN down 5.8e-3 / 1.6e-2: **no single matrix class stays below 1e-3 even with group 64**, so a mixed-precision split cannot reach the limit with these formats; the most tolerant (Q-like) class is only ~6 % of the FFN-dominated FLOPs.
Not measured: perplexity, code/math/JSON task accuracy, official-sampling quality (temperature 1.0, top-p 0.95, top-k 64), DFlash acceptance, end-to-end 2k-60k prefill, VRAM. They were skipped on purpose: the KL gate is failed by an order of magnitude, and an integer kernel is not wired into the engine, so a prefill number would be a guess. Layer-wise (per layer index) sensitivity was also not run; only matrix classes.

## Conclusion and what is left
1. A W4A8 integer-DPAS GEMM with per-row scales is real: 1.19x (per-token activations) over the library at N=2048 and 1.8x at N=512, and it fits in VRAM (4 bit weights stay 4 bit).
2. The quality cost of re-quantising the Q4_K weights is 20-90x over the limit for every format tried; activation int8 per 256 alone is already at 1.9e-3. Without a higher-precision source checkpoint this cannot be repaired by smarter rounding here (GPTQ/AWQ need the original weights and calibration; SmoothQuant would move the activation outliers into the weights, which are already 4 bit).
3. The decision is therefore not to adopt it: the best-quality variant that is faster (none) does not exist; the fastest (x1.19 on GEMM, roughly x1.1 on prefill) would fail quality by two orders of magnitude.
4. What would change this: an original-precision checkpoint to quantise from (per-row / group with GPTQ-style calibration), or finer activation groups (per 32) with exact Q4_K, which still needs the slower per-group flush.
Graphs: `img/xe2_w4a8_requant/` (`w4a8_requant_e2e_gemm`, `..._granularity_vs_accuracy`, `..._pareto`, `..._sensitivity`; PNG+SVG). The requested "Prefill throughput vs. context length" and "VRAM usage" graphs were not made (no end-to-end integration). Raw data: `data/xe2_w4a8_requant/`. Reproduce: `packaging/xpu/w4a8/` (`rq_run.py` micro-benchmark and accuracy, `qe.sh`/`qe_all.sh`/`qe_cls.sh` quality sweeps; need patches ggml/0011 and executorch/0011 and the dump files from `GGML_SYCL_DUMP_MATMUL=6656,19968,300,0:1:2,<prefix>,512`).
