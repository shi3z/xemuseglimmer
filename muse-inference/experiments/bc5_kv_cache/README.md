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

## What this does and does not show
* **Compression:** BC5 alone is exactly 4x (4 bits/value); with an FP16 scale per 64 values it is 3.76x ("about 4x" holds only without, or with a coarse, external scale).
* **vs INT4 at equal storage (4.25 bpv):** BC5 (+scale/64) is clearly better than symmetric INT4 (KL 0.050 vs 0.205, PPL 9.91 vs 11.51). **Asymmetric INT4 at 4.50 bpv is better than BC5 at 4.25** (KL 0.026 vs 0.050): BC5 has only 8 levels per 16 values (3-bit indices; the 4th bit/value is spent on endpoints), so the comparison depends on which INT4 variant is the baseline and on the 0.25 bpv difference.
* **The external FP16 scale gives BC5 almost nothing:** per-block 8-bit endpoints already adapt to range. Attention error, PPL and KL are flat in group size 16..256 and the raw (per-tensor) version is as good; the scale costs 0.25 bpv (G64) for no measurable gain here. The "FP16 scale per 64 elements" variant is therefore not supported as beneficial by this data.
* **Layout matters enormously for this model:** token-direction blocks work; channel-direction and 4x4 mixed tiles are catastrophic for both BC5 and INT4 on Qwen2.5-1.5B (PPL 30k-66k / 85). Qwen2.5 K has strong per-channel outliers, so mixing channels in one block/scale destroys the small ones. Not verified on other models.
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
