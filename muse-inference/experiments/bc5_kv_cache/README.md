# BC5 texture-compressed KV cache: independent reproduction attempt (Phase 1 done on CPU, Phase 2 NOT run)
Independent directory; no inference-engine file is touched. Branch `experiment-bc5-kv`. All numbers below are **measured** unless marked otherwise.

## Scope actually executed
| Item | Status |
|---|---|
| Exact BC5 UNORM/SNORM emulator (`bc5.py`): 8-bit/int8 endpoints, 3-bit indices, both palette modes (8-interp when e0>e1, 6-interp + {0,1}/{-1,1} otherwise), pack to the real 8-byte BC4 layout and an independent unpack path; self-test passes (`python bc5.py`) | done |
| Phase 1 tensor/attention grid (methods x layouts x group sizes 16..256) on real K/V | done, `results/phase1_tensor_grid.csv` |
| Phase 1 in-model PPL / logits-KL / top-1 agreement, 16 configurations | done, `results/phase1_ppl_kl.csv` |
| Phase 2 CUDA micro-benchmark | **source written and compile-checked only; NOT executed**: this machine has no NVIDIA GPU (`nvidia-smi`: no driver; lspci shows 2x Intel Arc Pro B60 only). `cuda/bc5_microbench.cu`, PTX in `results/bc5_microbench.sm89.ptx` contains `tex.2d.v4.f32` (**PTX, not SASS**: cuobjdump/nvdisasm are not installed, so SASS was not checked). No speed, bandwidth, register or occupancy numbers exist. Texture-throughput/DRAM-traffic need Nsight Compute, also unavailable. |
| Phase 3 (fused attention), Phase 4 (E2E, 8K-256K, RULER) | not started |

## Deviations from the brief (all forced by the environment)
* Model: **Qwen2.5-1.5B-Instruct** (28 layers, 12 Q heads, 2 KV heads, head_dim 128), the only Qwen available locally. "Qwen4-35B-A3B" is not present, and the disk has ~2 GB free. Results (especially the layout findings, see below) may not transfer to other models.
* Corpus: the repository's own markdown docs (English technical prose; no parquet reader/offline datasets), 1 sequence x 1024 tokens for the tensor grid, 3 x 1024 for PPL/KL. Small; **no confidence intervals**, single run, so differences of a few percent are not claims.
* Quantisation is applied to every token of the prompt (fake-quant of post-RoPE K and V, all 28 layers); a real cache would keep recent tokens or partial blocks in higher precision. Encoder is fast min/max + small endpoint search, not an optimal BC5 encoder (hardware encoders may be better).
* Hardware decode rounding (texture unit) was not compared with the emulator.

## Results (Qwen2.5-1.5B, official-free PPL setting: next-token PPL on the docs text, fp32 weights)
Storage cost per value includes FP16 side data (scale: 16/G bits, asym scale+min: 32/G; BC5 itself = 4 bits). Compression vs FP16 = 16 / bpv.
| config | bpv | compression | PPL (fp 9.499) | logits KL | top-1 agree |
|---|---|---|---|---|---|
| int8 token G64 | 8.25 | 1.9x | 9.494 | 0.0005 | 0.993 |
| int4 sym token G64 | 4.25 | 3.76x | 11.509 | 0.205 | 0.844 |
| int4 asym token G64 | 4.50 | 3.56x | 9.757 | 0.026 | 0.940 |
| int4 asym token G16 | 6.00 | 2.7x | 9.591 | 0.011 | 0.960 |
| BC5 UNORM, per-tensor affine (no scale) token | 4.00 | **4.0x** | 9.999 | 0.058 | 0.912 |
| BC5 SNORM, per-tensor scale token | 4.00 | **4.0x** | 9.923 | 0.057 | 0.910 |
| BC5 SNORM + FP16 scale/64 token | 4.25 | 3.76x | 9.910 | 0.050 | 0.915 |
| BC5 SNORM + FP16 scale/16 token | 5.00 | 3.2x | 9.949 | 0.050 | 0.913 |
| BC5 SNORM + shared K/V scale (RG pair) token G64 | 4.12 | 3.9x | 10.059 | 0.064 | 0.911 |
| BC5 SNORM + scale/64 **channel** layout | 4.25 | 3.76x | 29,987 | 8.29 | 0.017 |
| BC5 SNORM + scale/64 **mixed 4x4 tile** layout | 4.25 | 3.76x | 85.5 | 2.29 | 0.438 |
| int4 sym channel G64 | 4.25 | 3.76x | 66,606 | 9.14 | 0.008 |
Figures: `figs/phase1_attn_error_vs_bits.png/.svg` (attention-output error vs bits, all layouts/groups), `figs/phase1_kl.png/.svg`.

## Phase 1c: review follow-up (equal-bit baselines, K/V separation, layers, more data) - measured
Files: `ppl_eval2.py`, `layerwise.py`, `results/phase1c_*.csv`, `figs/phase1c_*.png/.svg`. Note: the docs corpus now contains more files than in Phase 1 (the repo grew), so absolute PPL differs from the table above (28.9 vs 9.5); compare only inside one table. Corpora: `docs` (6 x 1024 tokens) and `code` (repo Python/patch sources, 4 x 1024). Mean +- SD over sequences (not a confidence interval).

**Equal-bit comparison (token layout), logits KL vs unquantised KV:**
| config | bpv | docs KL (6 seq) | code KL (4 seq) | docs dPPL | code dPPL |
|---|---|---|---|---|---|
| INT8 G64 | 8.25 | 0.0004 | 0.0003 | -0.006 | +0.001 |
| INT4 asym G256 | 4.12 | 0.037+-0.013 | 0.032+-0.005 | +0.53 | +0.15 |
| INT4 asym G128 | 4.25 | 0.028+-0.007 | 0.024+-0.004 | +0.51 | +0.08 |
| INT4 sym G64 | 4.25 | 0.185+-0.056 | 0.244+-0.041 | +4.42 | +1.66 |
| INT4 asym G64 | 4.50 | 0.023+-0.008 | 0.020+-0.005 | +0.52 | +0.08 |
| BC5 SNORM, per-tensor scale | 4.00 | 0.047+-0.022 | 0.037+-0.008 | +0.63 | +0.17 |
| BC5 UNORM, per-tensor affine | 4.00 | 0.049+-0.024 | 0.037+-0.007 | +0.94 | +0.14 |
| BC5 SNORM + FP16 scale/64 | 4.25 | 0.046+-0.015 | 0.038+-0.005 | +1.19 | +0.12 |
**Correction to the first report:** at equal storage, asymmetric INT4 (G128, 4.25 bpv) has a lower KL than BC5 (4.00-4.25 bpv) on both corpora (0.028 vs 0.046; 0.024 vs 0.038), and INT4-asym G256 (4.12 bpv) is also at least as good as BC5 at 4.00. BC5 beats only *symmetric* INT4. "BC5 is better than INT4" therefore does not hold in this data; it holds against the weakest INT4 variant. Differences between BC5 variants (raw vs scale) are inside the sequence-to-sequence SD. INT8's tiny deviations around the baseline (-0.006) are at noise level.

**K vs V separation (docs, 3 seq, one side quantised at a time), logits KL:**
| layout | BC5+scale64 K-only | BC5+scale64 V-only | INT4a G128 K-only | INT4a G128 V-only |
|---|---|---|---|---|
| token | 0.019 | 0.038 | 0.012 | 0.020 |
| channel | **8.31** | 0.014 | **8.78** | 0.017 |
| mixed 4x4 tile | **2.31** | 0.039 | **4.36** | 0.028 |
Your hypothesis is supported: **V works in channel and tile layouts; K does not.** V-only channel-direction BC5 (KL 0.014) is even better than V-only token-direction (0.038) here. So a viable layout for this model is K: token-direction blocks, V: channel-direction (a 4x4 tile still costs V-only KL 0.039 for BC5 vs 0.028 INT4a).
**Layers (`figs/phase1c_layerwise_KV.png`, 1 sequence):** the K channel-outlier ratio (max / median channel RMS) is 5-188 (V: 2-9). With K quantised channel-direction (BC5+scale64) the attention-output error is 108% in layer 0 (outlier ratio 188) and 68% in layer 15 (ratio 44), and 20-30% elsewhere; correlation between outlier ratio and K-only attention error across layers is 0.88 (n=28, one sequence, not a causal proof). Tensor nRMSE alone does NOT reveal the failure (K nRMSE 0.14 vs 0.07 in token layout), so attention/PPL-level metrics are required.

## What this does and does not show
* **Compression:** BC5 alone is exactly 4x (4 bits/value); with an FP16 scale per 64 values it is 3.76x ("about 4x" holds only without, or with a coarse, external scale).
* **vs INT4 at equal storage:** SUPERSEDED by Phase 1c above (asymmetric INT4 at equal bits is better than BC5; only symmetric INT4 is worse). Original wording: BC5 (+scale/64) was better than symmetric INT4 (KL 0.050 vs 0.205). Asymmetric INT4 at 4.50 bpv was better than BC5 at 4.25 (KL 0.026 vs 0.050): BC5 has only 8 levels per 16 values (3-bit indices; the 4th bit/value is spent on endpoints), so the comparison depends on which INT4 variant is the baseline and on the 0.25 bpv difference.
* **The external FP16 scale gives BC5 almost nothing:** per-block 8-bit endpoints already adapt to range. Attention error, PPL and KL are flat in group size 16..256 and the raw (per-tensor) version is as good; the scale costs 0.25 bpv (G64) for no measurable gain here. The "FP16 scale per 64 elements" variant is therefore not supported as beneficial by this data.
* **Layout matters enormously for this model (see Phase 1c for the K/V split):** for K, channel-direction and 4x4 tiles are catastrophic for BC5 and INT4 (PPL 30k-66k / 85 when both K and V were quantised); V alone is fine in those layouts. Qwen2.5 K has strong per-channel outliers, so mixing channels in one block/scale destroys the small ones. Not verified on other models.
* RG pairing is numerically neutral when scales are separate (R and G are independent BC4 blocks); only a shared scale changes quality (slightly worse here: KL 0.064 vs 0.050).
* Hardware-decode advantage conditions (the primary question): **not determined**. Needs an NVIDIA GPU. A Vulkan compute substitute on the B60 was later run (see the Intel Xe2 section) and is reference data for other hardware only.

## Muse-Glimmer-1.5-30B real KV (measured; tensor-level only)
Env-gated dump (`glimmer/0001-kv-dump.diff`, default OFF, experimental checkout only, NOT in main; `glimmer/dump_glimmer_kv.py`): one 2,932-token prompt (repo-independent English text, `A60k.txt` prefix), greedy, engine KV storage = FP16, 52 layers (13 global + 39 sliding-window layers stored flat), 2 KV heads x head_dim 128. Dump: 162 MiB, first 2,816 valid rows/layer evaluated, 6 global + 6 sliding layers sampled (`glimmer/eval_glimmer_kv.py`, `results/glimmer_tensor_grid.csv`).
Limits: no real queries were dumped, so the attention number is a **proxy** (queries = the last 256 K rows of the same head), not the model's attention error; no PPL/KL on Glimmer (the engine has no BC5 KV mode; an in-engine fake-quant would need a further patch).
| config (G64) | bpv | nRMSE K | nRMSE V | attention proxy err |
|---|---|---|---|---|
| INT8 token | 8.25 | 0.004 | 0.006 | 0.002 |
| INT4 sym token | 4.25 | 0.081 | 0.110 | 0.0345 |
| INT4 asym token | 4.50 | 0.051 | 0.079 | 0.0221 |
| BC5 SNORM per-tensor scale, token | 4.00 | 0.070 | 0.106 | 0.0302 |
| BC5 SNORM + FP16 scale/64, token | 4.25 | 0.072 | 0.107 | 0.0310 |
| BC5 SNORM + FP16 scale/64, channel | 4.25 | 0.134 | 0.132 | 0.0364 |
| BC5 SNORM + FP16 scale/64, 4x4 tile | 4.25 | 0.114 | 0.124 | 0.0361 |
* Same ordering as Qwen: BC5 ~ between symmetric and asymmetric INT4 in error; group size / external scale changes nothing for BC5 (G16..256: nRMSE K 0.071-0.072, proxy 0.0304-0.0312).
* Unlike Qwen2.5, **Glimmer's channel and tile layouts are not catastrophic at tensor level** (nRMSE K 0.134/0.114 vs 0.072 token; proxy 0.036 vs 0.031). Whether that stays true for real queries/PPL is not measured; the Qwen result shows tensor nRMSE alone can hide a failure.

## Intel Xe2 texture-unit measurement (Vulkan compute, B60) - REFERENCE FOR OTHER HARDWARE, not the requested CUDA Phase 2
Everything here is Intel Arc Pro B60 (Xe2), Mesa Vulkan driver, **not NVIDIA tex2D**; it says nothing about NVIDIA. The NVIDIA/CUDA Phase 2 remains NOT executed.
**Correctness first** (`vulkan/bc5_check.c`, run on both B60s): BC5 UNORM and SNORM images (1,048,576 random texels each = random block bytes), sampled with `texelFetch` and with a NEAREST (no filtering, normalised coords at texel centres) sampler, versus the CPU reference of the D3D10 BC4 rule: max abs error 2.5e-5 (UNORM) / 6.3e-5 (SNORM), 0 texels above 1e-3 (1/255 = 3.9e-3). So the Xe2 texture unit expands BC5 per the D3D rule (SNORM -128 clamped to -127; 6-interp mode with 0/1 constants) to within fp16-class output precision, and the emulator in `bc5.py` matches it.
**Timing** (`vulkan/bench.c`, `bench.comp`; run only while the 100-problem sweep was paused; reproducible on both B60s within a few %: `results/vulkan_bench_dev{0,1}.csv`). Every mode reads/decodes the same number of KV values (32 per 16-byte BC5 block; FP16 reads 64 B per 32 values, INT4 16 B). Median of 7 batches x 40 back-to-back dispatches, wall clock per dispatch (GPU timestamps agree within ~7%). Pattern random_block = a bijective hash over block ids (neighbouring threads hit blocks scattered over the whole working set, like sparse attention). Not measured (tools unavailable): registers, occupancy, texture throughput counter, DRAM traffic, L2 size/hit rate. Points at 1-4 MiB are launch-overhead dominated and not usable; "fits L2" vs "exceeds L2" is therefore only approximated by the working-set sweep (the L2 size of this part was not queried).
Time for one full pass over 1 GiB of KV values (as FP16), contiguous / random-block, ms:
| mode | stored bytes | contiguous | random-block |
|---|---|---|---|
| FP16 load | 1024 MiB | 2.41 (446 GB/s) | 9.55 |
| INT4 software decode | 256 MiB | **0.63** | 9.46 |
| BC5 software decode | 256 MiB | 1.80 | 9.47 |
| BC5 texture unit, `texelFetch` x16 per block | 256 MiB | **6.31 (slowest)** | 17.6 |
| BC5 texture unit, `textureGather` x8 per block | 256 MiB | 1.54 | 9.71 |
* **BC5 hardware decode is slower than INT4 software decode in every contiguous configuration** (best BC5-HW variant 1.54 ms vs INT4 0.63 ms at 1 GiB; 0.39 vs 0.16 ms at 256 MiB). Reported as is.
* The texelFetch-style hardware path is even slower than BC5 *software* decode (3.5x). The gather variant (8 gathers instead of 16 fetches) is 1.17x faster than software BC5 and 1.57x faster than FP16 loads for contiguous reads. Its decode correctness was not separately verified (timing-only variant); the texelFetch/nearest path is the verified one.
* Random-block access at large working set: every mode except texelFetch collapses to the same ~9.5 ms: that is memory-request bound (16-byte blocks out of 64-byte lines), so compression gives no benefit there, and the texture path (texelFetch) is worse.
* Caveats favouring INT4 in this micro-benchmark: the INT4 kernel uses a constant scale (no per-group FP16 scale load, which would add 0.25 bpv traffic) and a trivial decode; the kernels are not tuned (one-block-per-thread, scalar math); input bytes are random (FP16 NaN/denormal paths not controlled). BC5 hardware on this GPU was also tested only through compute shaders.
* Conditions where the hardware decode has an advantage: none found for INT4-software as the competitor on this GPU. Against FP16 it wins only in the gather variant, contiguous, working sets >= 16 MiB-as-fp16 (e.g. 1.57x at 1 GiB), when 4x compression of the stored KV is the goal anyway.
Figure: `figs/vulkan_bc5_decode_time.png/.svg`.

## What is NOT done
NVIDIA CUDA Phase 2 (including SASS check), Phase 3 fused attention (no real fused kernel was written; the Vulkan kernels only sum values), Phase 4 E2E (8K-256K, RULER), Sparse-Index compression, Glimmer PPL/KL, a proper BC5 encoder, L2-capacity-split measurements with counters.

## Reproduce
```
python bc5.py                      # emulator self-test
python collect_and_grid.py         # ~8 min CPU, writes results/phase1_tensor_grid.csv
python ppl_eval.py                 # ~35 min CPU, writes results/phase1_ppl_kl.csv
python plot_phase1.py
nvcc -O3 -arch=sm_89 -o bc5_microbench cuda/bc5_microbench.cu && ./bc5_microbench 64 contiguous   # needs an NVIDIA GPU; not run here
```
(run with a Python that has torch + transformers; here `/data/autoinkling/venv/bin/python -I`, CPU only.)
