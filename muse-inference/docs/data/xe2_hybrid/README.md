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
