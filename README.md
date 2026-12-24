# xemuseglimmer

Xe2 (Intel Arc Pro B60 / Battlemage) port of [meta-models/muse-inference](https://github.com/meta-models/muse-inference).
The native ggml engine (ExecuTorch `backends/native`) is built with its SYCL backend, and two small patches remove
bottlenecks found while profiling Muse-Glimmer-1.5-30B (`native-int4`) on the GPU.

`muse-inference/` is the upstream tree imported as a baseline commit; all Xe2 work lives in
`muse-inference/packaging/xpu/` and `muse-inference/docs/xe2.md`.

## Benchmark results

Setup: Arc Pro B60 (Xe2, 24 GB, 456 GB/s), one GPU (`sycl:1`), oneAPI 2026.2 (icpx), Level Zero, host Core i7-8700.
Model: Muse-Glimmer-1.5-30B `native-int4` (15.7 GB, Q4_K, dense, 52 layers) plus the `dflash2` draft.
Greedy decoding, 200 new tokens, code prompt, 3 runs each (spread < 1%). Numbers are the engine's own
`completion_tokens / decode_ms`, not wall-clock differences. Everything below uses the JIT SYCL build.

| Configuration | Decode tok/s | Speedup |
|---|---|---|
| Plain decode (no DFlash) | 24.8 | 1.0x |
| DFlash (`n_draft=7`), upstream ggml | 50.5 | 2.0x |
| DFlash (`n_draft=7`), with patch 0001 | 82.3 | 3.3x |
| DFlash (`n_draft=15`, the engine default), with patch 0001 | **97.0** | **3.9x** |

**Above 100 tok/s** (round 3, `n_draft` unset = 15 or the best fixed value, greedy, 200 tokens, 3 runs):
**JSON generation 115 tok/s (4.6x)** and **math 108 tok/s (4.4x, n_draft=11)**; 1024-token runs hold it (JSON 118.9, math 97-108).
Code generation tops out at 97 tok/s and natural language at 44 tok/s (1.8x). Per-prompt table in "Round 3" below.

Patch 0001 alone gives 1.63x over unpatched DFlash.

Round-1 `n_draft` sweep (decode tok/s, 1 run each; superseded by round 3, which shows n=7 is the worst point and the engine default 15 is better):

| n_draft | 3 | 5 | 7 | 11 | 15 |
|---|---|---|---|---|---|
| Code prompt | 63.6 | 81.0 | 82.6 | 94.7 | 97.4 |
| Prose prompt | 50.2 | 54.5 | 51.2 | 49.6 | 46.8 |

Prefill (not optimised, measured only): about 609 tok/s slope (about 35 TFLOPS fp16) plus about 2.9 s fixed
first-call cost (weight reorder and JIT). A 2729-token prompt takes 7.5 s.

Not measured: warm TTFT, VRAM, two-GPU use, logit/KL or task-quality benchmarks, XMX counters (VTune does not
recognise the host CPU; only unitrace kernel times were collected).

### Round 2: accuracy, host idle, verify kernel

Full detail in `muse-inference/docs/xe2.md` ("Round 2"). Baseline kept as tag `baseline-82tps`.

| Code prompt, decode tok/s (3 runs, no diagnostics) | n_draft=7 (default) | n_draft=15 |
|---|---|---|
| Round 1 result, reproduced this round | **82.4** (±0.1) | **97.1** (±0.2) |
| `GGML_SYCL_XMX_KS=8` (patch 0002, opt-in) | 79.7 (±0.2) | 97.0 (knob does not apply) |

- **Per cycle** (n_draft=7): ~60 ms = verify 48.3 + draft 12.4 + host 0.4; 4.88 committed tokens per verify, 57.1% of
  proposals accepted. n_draft=15: verify 54.5 + draft 13.9 + host 0.6, 6.45 committed per verify, 37.8% accepted.
- **GPU idle** is about 5 ms per cycle (8%) at n_draft=7 and about 7 ms (10%) at n_draft=15. The earlier "26 ms host
  wait per verify" was an artefact of tracing and is not present untraced.
- **Verify accuracy** against plain decoding on identical contexts (4 prompts, 482 rows): top-1 agreement 99.4%, KL mean
  4e-4, max |logit error| 1.4. Greedy output still flips at near-ties (0.03-0.14 logit gaps) on 3 of 4 prompts, after
  18-195 tokens; the old fp16-expansion path has the same error level.
- **Verify kernel**: an 8-thread K split of the 8-column XMX tile makes the verify 5% faster (48.3 -> 46.0 ms) with no
  accuracy loss, but draft acceptance moves with the changed rounding and end-to-end speed is flat to slightly lower, so
  it is **not** the default. Goal "code > 100 tok/s" was **not** reached.

### Round 3: DFlash cost structure and adaptive draft length

Greedy, 200 generated tokens, 3 runs (tok/s, clean runs). Plain decode is 24.8 tok/s on all prompts; peak VRAM 16.1 GB plain, 18.6 GB with DFlash.

| prompt | n_draft=7 (round-1 setting) | n_draft=15 (engine default) | best fixed n | adaptive (opt-in) |
|---|---|---|---|---|
| code | 82.3 | 96.9 | 97.0 (15) | 95.8 |
| natural language | 40.5 | 41.1 | 43.9 (9) | 44.8 |
| math | 91.0 | 99.6 | 108.0 (11) | 98.3 |
| JSON | 98.9 | 115.1 | 115.1 (15) | 105.6 |

- The draft block is 16 tokens, so n_draft is capped at 15 (19/23/31 are refused by the engine).
- Verify costs 38.5 ms (1 proposal) to 54.4 ms (15), with a step at 6-8 rows; draft 9-12 ms; everything else under 1 ms. n_draft=7 sits on the worst point of
  that curve: leaving `n_draft` unset (= 15) is 8-18% faster than 7 on every prompt, with no code change. Code generation still tops out at 97 tok/s (>100 is only reached on math and JSON); the 100 tok/s code goal is not met.
- `DFLASH_ADAPTIVE=1` (opt-in) picks the length that maximises expected committed tokens per second. It avoids the bad cases of a fixed length (natural language, 1024 tokens: 42.4 vs 33.8 tok/s for fixed 15)
  but loses 1-8% to fixed 15 on high-acceptance prompts and was worse under sampling, so it stays off by default. Changing the draft length costs ~4-6 ms per change (shape change).
- A K-split knob for the 16-column kernel (draft + verify) gave nothing; the default is already optimal. Accuracy is unchanged (top-1 99.1-99.6%, mean KL 2-3.3e-4; round-2 reference 99.4% / 4e-4).
- Graphs (`muse-inference/docs/img/xe2/*.png|svg`), raw data (`muse-inference/docs/data/xe2_round3`) and all details: `muse-inference/docs/xe2.md`, "Round 3".

## What was found

- Plain decode is already at the memory roofline: 15.7 GB per token at 456 GB/s is 34.4 ms, and the measured device
  time is about 34 ms (about 40 ms wall). Kernel work cannot speed it up; only reading fewer bytes per token can.
- Speculative decoding (DFlash) is therefore the lever, but the draft model's weights only see 16 activation columns.
  `should_reorder_tensor` reordered Q4_K weights only for 8 or fewer columns, so every draft matmul fell back to
  dequantize-to-fp16 plus a generic oneMKL GEMM.
- Patch 0001 allows the reordered layout, and so the XMX/ESIMD kernels, for up to 80 columns.

## Correctness

DFlash output is not bit-identical to plain greedy decoding, before or after the patch (batch-dependent rounding at
near-ties). Common prefix with plain greedy over 4 prompts x 200 tokens: 1447/3476 characters before, 2149/3476 after.
No quality benchmark was run.

## Build

```bash
source /opt/intel/oneapi/setvars.sh
export LIBZIP_DIR=<libzip prefix> MKL_CMAKE_DIR=<MKL cmake dir>
muse-inference/packaging/xpu/configure_xe2.sh   # applies the patches, then configures with ggml SYCL
```

See `muse-inference/packaging/xpu/configure_xe2.sh` for the required ExecuTorch checkout (pinned commit
`3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574`) and cmake flags.

## Reproduce

```bash
# <build> = build directory, M = model.ptn, T = tokenizer.json
muse-inference/packaging/xpu/bench_stats.sh <build> M T sycl:1 3 200 --                                   # plain
muse-inference/packaging/xpu/bench_stats.sh <build> M T sycl:1 3 200 -- -dflash -dflash_draft dflash2.ptn -dflash_n_draft 7
GGML_SYCL_XMX_MAX_COLS=8 ...   # same DFlash run, reproduces the unpatched 50.5 tok/s
python muse-inference/packaging/xpu/check_greedy.py        # DFlash vs plain greedy agreement
# round 3
python3 muse-inference/packaging/xpu/dflash_sweep.py <build> M D T sycl:1 out.jsonl --nd 1,3,5,7,9,11,15 --prompts code,nl,math,json --reps 3 [--diag]
python  muse-inference/packaging/xpu/dflash_report.py clean.jsonl diag.jsonl docs/img/xe2 cmp_200.jsonl,cmp_1024.jsonl   # graphs + table (numpy, matplotlib)
DFLASH_ADAPTIVE=1 ... -dflash_n_draft 15                     # opt-in adaptive draft length
```

## Layout

- `muse-inference/packaging/xpu/configure_xe2.sh`: build script
- `muse-inference/packaging/xpu/patches/`: ggml patch (reorder wide-batch weights) and ExecuTorch runner patch (`[stats]` line)
- `muse-inference/packaging/xpu/bench_stats.sh`, `bench_cycle.sh`, `check_greedy.py`, `compare_logits.py`, `accuracy_suite.py`: benchmark, per-cycle metrics, and logit-level accuracy tools
- `muse-inference/docs/xe2.md`: full findings, profiles, failed hypotheses (including AOT `frexpf` failure), remaining work

## Round 4: prefill baseline and wide-batch GEMM

Warm prefill is ~600 tok/s (650 at 509 tokens, 491 at 14k, 264 at 60k; 3-4 % lower with DFlash). Time to first token of the first
request of a process was 2.9 s (Level Zero module creation); a start-up warm-up (`MUSE_WARMUP=1`) brings it to 61 ms.
Inside a 507-row chunk the library FP16 GEMM runs ~71 TFLOPS (49 % of GPU time) and the per-call Q4_K -> FP16 dequantisation costs
23 % (60 % of memory bandwidth). The fused int8-DPAS kernel saturates at ~29 TFLOPS for any N, so it only beats the library path for N = 80-190.
Tested and not adopted: wider fused range (+8 % for 81-192-row prompts only), a wide dequant kernel (+14-16 % slower). The 1000 tok/s target
needs a fused kernel about twice as efficient as today's or a larger exported chunk; 2000 tok/s exceeds the fp16 peak. Details, graphs
and raw data: `muse-inference/docs/xe2.md` (sections 4.x), `muse-inference/docs/img/xe2_round4/`, `muse-inference/docs/data/xe2_round4/`.

Round 5 result (warm prefill, 2k / 7k / 14k tokens): 609 -> 751, 561 -> 658, 485 -> 556 tok/s (x1.15-1.23), decode unchanged (plain 24.6, DFlash 69 tok/s on the test prompt). Recommended: `MUSE_WARMUP=1 MUSE_MAX_STEP_TOKENS=2048 -prefix_cache_entries 4 -prefix_checkpoint_prompt_end every`. The 1000 tok/s prefill target was not reached. Lifting the chunk cap to 2048 rows (`MUSE_MAX_STEP_TOKENS=2048`) raises prefill by 9-20 % (733 tok/s at 2k tokens, outputs and DFlash acceptance unchanged); the existing prefix cache (`-prefix_cache_entries 4 -prefix_checkpoint_prompt_end every`) cuts TTFT of a 3.6k-token conversation turn from 5 s to 0.05-0.5 s. Details in `muse-inference/docs/xe2.md` (Round 5). Mask-aware flash attention (patches executorch/0010 + ggml/0010, on by default for prompts >= 3k tokens) skips the key ranges that the sliding-window / causal mask excludes: prefill at 14.5k / 30k / 61k tokens 560 -> 675, 425 -> 595, 282 -> 475 tok/s (x1.2 / x1.4 / x1.7 over the previous default; short prompts and decode unchanged). It is not bit-identical to the unskipped run (summation order; KL ~3e-4, top-1 215/216, greedy text equal on the test set). Disable with `GGML_SYCL_FA_SKIP=0`. A W4A8 integer-DPAS GEMM that keeps the Q4_K weights (exact decomposition, `bench/w4a8_dpas_bench.cpp`) was measured as an experiment: 2.25x faster than the library path at N=128 but 20-40 % slower at N >= 512, so it is not used in the engine (`docs/xe2.md`, last section). A second experiment re-quantised the weights for integer DPAS (per-row / group scales, branch `experimental-w4a8-requant`, not merged): up to 1.19x faster GEMM, but every format missed the quality limit (mean KL 0.001) by 20-90x when measured with fake quantisation in the real prefill, so it was not adopted; details in `muse-inference/docs/xe2.md`.

## Status

Native engine and runner binary only. Python wrapper, wheel and catalog integration for an `xpu` variant are not done.
