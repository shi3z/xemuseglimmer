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
* Hardware-decode advantage conditions (the primary question): **not determined**. Needs an NVIDIA GPU. A possible substitute is a Vulkan compute test on the B60 (BC5 sampled image, `glslc`/`vulkaninfo` exist), which would be a different API/hardware from the brief and was not started.

## Reproduce
```
python bc5.py                      # emulator self-test
python collect_and_grid.py         # ~8 min CPU, writes results/phase1_tensor_grid.csv
python ppl_eval.py                 # ~35 min CPU, writes results/phase1_ppl_kl.csv
python plot_phase1.py
nvcc -O3 -arch=sm_89 -o bc5_microbench cuda/bc5_microbench.cu && ./bc5_microbench 64 contiguous   # needs an NVIDIA GPU; not run here
```
(run with a Python that has torch + transformers; here `/data/autoinkling/venv/bin/python -I`, CPU only.)
