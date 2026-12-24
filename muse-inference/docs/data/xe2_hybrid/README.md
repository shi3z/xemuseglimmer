# Agent-hybrid experiment (branch experimental-agent-hybrid, from stable main 4b7e30d)

## Phase 1: Q4_K GEMM path crossover (kernel only, unchanged Q4_K weights, int8 path includes activation quantisation)
Raw: phase1_gemm_paths.jsonl, table: phase1_table.md. Reproduce: packaging/xpu/bench/hybrid_gemm_sweep.py.
Exact W4A8 DPAS (TR=1, best NB) vs best FP16 path:
- N=48..256 on FFN up/gate and down: int8 wins x1.07-1.54 (N=128: 0.76 vs 1.17 ms on 6656x19968).
- N<=32: fused FP16 wins (int8 launch/quantisation overhead). N>=384: library GEMM wins (x0.46-0.95 for int8).
- kv 6656x256: fused/library always win (int8 x0.19-0.7).
- A TR>1 (several weight tiles per thread) variant was tried: NB=3,TR=2 gave N=2048 14.0 ms vs 12.8 (TR=1, NB=4); no gain, TR=4 slower. Kept TR=1.
Conclusion: a shape-aware dispatch would only pay in a 48<=N<=256 window and by <=1.5x on two matrices; engine integration needs a second repacked weight copy (+8% weights) or conversion of the SoA-reordered layout. Not integrated (see below why Phase 2 shows that window is rarely the bottleneck).

## Phase 2: cached incremental prefill (prefix cache hit, context A then A+new tokens)
Raw: phase2_inc_*.txt, driver phase2_inc.sh. Context 8k/16k/32k/60k (actual 7.6k/16.2k/32.5k/61.3k tokens), appended 22, 8, 33, 59, 165, 301, 585 tokens (prefill_ms of the appended request only):
- base (default MKL FA min rows 32): 16k: 219/188/207/486/694/1157/2166 ms; 60k: 419/473/296/638/1051/1881 ms.
- Unitrace (16k + 63 tokens): 302 ms device time = Q4_K fused GEMM 115 ms + library GEMM 93 + FA pipeline ~50 ms; so GEMM dominates, attention is ~17%.
- Forcing TILE/VEC attention for small appends (MKL_FA_MIN_Q=256/1500): worse (up to 3x at 60k). Rejected.
- New knob GGML_SYCL_MKL_FA_MIN_Q (default 32, patch ggml 0012). MIN_Q=8 sends 8..31-row requests through the MKL pipeline: 8-/22-token appends 16k: 219->163, 188->120 ms; 32k: 316->184, 286->133; 60k: 419->157, 473->164 ms. >=33 tokens unchanged.
- Side effect: DFlash 16-row verification now uses the MKL pipeline: decode with 16k context 23.9 -> 29.3 tok/s (8k: 36.9 -> 41.9). Plain 1-row decode must NOT use it (MIN_Q=1: 20.0 -> 14.0 tok/s).
- Greedy text identical (md5) for plain and DFlash at 16k, MIN_Q 32 vs 8. KL/top-1 not run (not bit-identical numerics expected like earlier FA changes).

## Phase 1 (round 2): MIN_Q=8 validation (decode, verify, TTFT, VRAM, teacher-forced logits)
Raw: phase1_minq_validation.jsonl (driver packaging/xpu/bench/minq_validate.py; plain 1-row decode is the reference and never uses the MKL path, MIN_Q >= 2 keeps it unchanged).
DFlash greedy, 96-128 new tokens (tok/s medians of 2 runs from phase2_dynamic_vs_static_real_model.txt):
| context | stock MIN_Q=32 | MIN_Q=8 | verify fwd ms stock -> 8 | peak VRAM |
|---|---|---|---|---|
| 8k  | 31.9 | 36.9 (x1.16) | 97.0 -> 92.8 | 20.0 GiB both |
| 16k | 24.0 | 28.4 (x1.18) | 125.3 -> 101.6 | 22.1 GiB both |
| 30k | 21.1 | 31.5 (x1.49) | 175.2 -> 115.1 | 22.1 GiB both |
Plain decode: 22.3 / 20.1 / 17.4 / 13.5 tok/s at 8k / 16k / 30k / 60k (unchanged by MIN_Q). **DFlash does not fit 24 GB beyond ~30k tokens (32.4k: "not enough device memory"), so 32k/60k are plain only.**
TTFT (cold prefill, large chunks never use the path): 8k 10.5 s, 16k 24.6 s, 30k 50.5 s, 60k 130 s - identical within noise.
Verify vs plain, identical-context rows (compare_logits.py): top-1 8k 17/18 both, 16k 97/98 both, 30k 104/104 both; KL mean 8k 8.9e-5 -> 8.7e-5, 16k 3.5e-4 -> 4.6e-4, 30k 4.2e-4 -> 4.7e-4. DFlash(32) vs DFlash(8) same context: top-1 100%.
Boundaries (Aedge prompt of 2,106 tokens crossing the 2048 sliding window and 2048 chunk, then cached +8/+12/+20/+31 tokens, 8 greedy steps each): cached append vs cold prefill (no prefix cache) top-1 32/32 vs 25/26, KL mean 3.5e-3 (max 9.6e-2) stock vs 7.4e-4 (max 1.1e-2) MIN_Q=8: the restore/append path itself carries that numerical noise at stock; MIN_Q=8 is not worse.
Verdict: MIN_Q=8 is a main candidate (default changed to 8 in patch 0012). Not yet merged to main.

## Phase 2 (round 2): attention path map
Raw: phase2_attn_microbench*.jsonl (bench/attn_bench.cpp, 8 ops per graph). Figure: img/xe2_hybrid/attn_dispatch_heatmap.png.
- MKL pipeline has ~0.33 ms fixed cost; TILE/VEC scale with rows x kv. Crossover rows: ~100 at kv 2K, ~16 at 8K, ~13 at 16K, ~8 at 32K, ~5 at 60K; rows >= 256 always MKL for kv >= 2K.
- Sliding layers (ring of window + chunk slots) are always short-KV, global layers carry the full context.
- Dynamic threshold max(6, 200000/kv) (patch-free experiment, GGML_SYCL_MKL_FA_DYN_C) vs static 8 on the real model: 8k 31.9 vs 36.9 tok/s (worse), 16k 28.4 = 28.4, 30k 31.4 = 31.5. The micro-benchmark under-estimates MKL for the real shapes, so the complexity is not adopted (failed hypothesis).
