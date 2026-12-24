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

## Correction after the draft-length sweep (supersedes the MIN_Q=8 verdict above)
MIN_Q=8 sends 8-row verifies (n_draft=7) to the MKL pipeline, which is slower in the real model too (16k: 40.3 -> 30.3 tok/s at n_draft 7). Final candidate: **GGML_SYCL_MKL_FA_MIN_Q=12 (patch 0012 default) + n_draft=7 for contexts >= 8K**; 16-row verifies (n_draft 15) and appends of >= 12 rows still use MKL.

## Phase 3: draft length vs context (DFlash greedy, prose prompts, tok/s, 2 reps; raw phase3_4_nd_*.txt, driver bench/ndraft_sweep.sh)
| ctx | n_draft 3 | 5 | 7 | 9 | 11 | 15 | verify fwd ms (n=7 / 15) | tokens per verify (7 / 15) |
|---|---|---|---|---|---|---|---|---|
| 8k stock thr. | 42.9 | 43.8 | **44.3** | 40.7 | 40.0 | 33.1 | 79 / 103 | 3.56 / 3.48 |
| 16k | 37.9 | 37.9 | **40.3** | 33.1 | 28.3 | 23.2 | 84 / 122 | 3.48 / 2.96 |
| 30k | 34.2 | 33.1 | **36.5** | 29.0 | 26.0 | 22.3 | 106 / 173 | 4.10 / 4.00 |
Longer drafts do not raise tokens/verify at these contexts while the verify forward grows 40-60 % (attention over the long KV for every extra row), so n_draft=7 gives x1.3 / x1.7 / x1.6 over 15 at 8k / 16k / 30k (stock thresholds). Thresholds: MIN_Q=8 hurts n_draft 7 (see above), MIN_Q=12 equals stock for n_draft 7 (43.3/38.7/35.3, within noise), dynamic max(6,200000/kv) is worse at 30k (31.8). Per-request adaptive length (existing DFLASH_ADAPTIVE) under official sampling, tok/s fixed 7 / fixed 15 / adaptive: 8k 26.4 / 19.2 / **27.3**; 16k 23.3 / 19.3 / **23.8**; 30k 15.6 / 18.2 / **20.0** (1 run each, text-dependent, +-10 %); under greedy fixed 7 is best (53.4/45.1/39.0 vs adaptive 50.6/39.5/31.6). Not measured separately: draft latency alone (host-side draft+commit overhead is 1-8 ms per cycle from decode_ms/verifies minus verify forward, growing with context) and GPU idle time (no VTune/unitrace run for this). Graph-shape switching cost: lengths were fixed per run; adaptive changes length only when the expected rate improves by >3 % (existing hysteresis).

## Phase 4: DFlash sampling (official T=1, top_p 0.95, top_k 64) - findings
Official algorithm (z-lab/dflash model.py, DFlash2): temperature, then top-k, softmax, top-p, renormalise; at T>0 the draft path is *sampled* from softmax(candidate scores/T) (without top-p/top-k), accepted with min(1, p/q) where p is the filtered target probability, residual max(p-q,0) on rejection, bonus from the target. The upstream CUDA engine of this repo additionally couples draft and target with the same per-position Gumbel noise, but its `coupled_temperature` is 0 (greedy draft) whenever the session filters the target distribution, i.e. with top-p/top-k.
Ours: draft = greedy path, accept iff the target's own seeded draw at that position equals it (delta-draft case of the same rejection scheme: acceptance p(d), correction ~ residual). It is lossless to the filtered target distribution and the order temperature -> top-k -> top-p matches the official one. Our dflash2.ptn exports only `draft_forward`/`draft_tokens` (no `dflash2_sample`, no q), so sampled drafts with q-weighted rejection cannot be run without re-export + a drafter change (large; not attempted).
Measured (SAMPLE_DIAG, sd.txt, n_draft 15): mean target probability of the drafted token vs of the target's top-1 token: code 0.82 vs 0.88, json 0.82 vs 0.89, math 0.90 vs 0.92, prose 0.53 vs 0.63 (0.51 vs 0.64 at 8-16K): the draft already proposes the target's mode (draft==argmax 0.62-0.98), so a better deterministic draft could add at most ~0.05-0.13 per position. The low acceptance of prose (tokens/verify 1.9-2.4 sampled vs 6.7-8.0 greedy) is the target's own entropy at T=1: acceptance of any deterministic draft <= p(top-1). Only a sampled draft with an accurate q (acceptance sum_x min(p,q)) can exceed that bound; that is the open lever, not measurable here. Per-position conditional acceptance is nearly flat in position (figure), so tokens per verify grow ~geometrically and the optimal draft length is class dependent (short for prose, long for code/math/json) -> adaptive length. Context dependence: prose 8K vs 16K p(draft) 0.46 vs 0.55 (different text, n=1), greedy tokens/verify 5.3 -> 3.9 (decline). Draft-confidence correlation and confidence-based early stop: not measurable (the artifact does not expose draft probabilities); the existing accept-rate-driven adaptive length is the available substitute. Target distribution never altered.
Short-context speeds with official sampling in this run (nd 15): code0 149 tok/s (greedy 166), math 91, json 49-62, code2 37, prose 21-27; the 100 tok/s goal is reached only on highly predictable code/math.

## Phase 5: synthetic agent session (10 turns, prefix grows 3.6k -> 17.6k tokens, tool outputs 3-20 KB, T=1 top-p 0.95 top-k 64, DFlash, 120 new tokens/turn, 1 run each)
| config | total prefill s | est. decode s | total (excl. 19.6 s start-up) | TTFT p50 / max | decode tok/s (derived) |
|---|---|---|---|---|---|
| no prefix cache, stock, n_draft 15 | 162.1 | 47 | 209 | 16.3 / 28.1 s | 20.5 |
| prefix cache, stock, n_draft 15 | 30.8 | 49 | 80 | 1.9 / 9.8 s | 22.5 |
| prefix cache, MIN_Q=12, n_draft 7 | 31.0 | 29 | **61** | 1.9 / 9.8 s | 33.4 |
| prefix cache, MIN_Q=12, adaptive | 31.0 | 32 | 64 | 1.9 / 9.8 s | 29.8 |
x3.4 faster than the no-cache baseline, x1.3 over the cache alone. Cache hit rate 9/9 follow-up turns (checkpoint at every prompt end). Caveats: the history contains user/tool text but not the model's own earlier answers (synthetic), the output length per turn varies (sampled), single run, tool-call/task success rates were not measured (no task harness here). Raw: phase5_agent_*.txt, driver phase5_agent*.sh.

## Phase 6: high-precision checkpoint (web, 2026-12-24)
Available and ungated: `meta-models/Muse-Glimmer-1.5-30B` (BF16 safetensors, 12 shards, 59.6 GB, Apache 2.0 + usage policy; no FP16 variant). Also official INT4/NVFP4/GGUF(Q4_K)/ExecuTorch repos and a BF16 DFlash-2 drafter (`-assistant`, 5.5 GB). The model card says the 4-bit weights are QAT/QAD-trained with group 256, FP16 scale + fractional zero-point and the Q4_K GGUF replicates those codes losslessly; it warns that re-quantising dequantised weights at smaller groups costs ~3 % perplexity - consistent with the requant experiment here (KL 1.8e-2..9e-2). `/data` has 4.1 GB free, so the 59.6 GB download was not attempted; it would also need ~60 GB scratch for any re-export. No ExecuTorch export recipe is published. Requant work stays suspended.

## Failed / rejected hypotheses (this round)
- Dynamic MKL/TILE threshold max(6, 200000/kv): no gain over a static threshold in the real model (micro-benchmark under-predicts MKL for real shapes).
- Forcing TILE/VEC for short appends: up to 3x slower at 60k.
- MIN_Q=8: hurts 8-row verifies (n_draft 7); replaced by 12.
- Integer-DPAS integration: on hold (extra weight copy).
- Sampled-draft rejection (official DFlash2 path): needs q from the drafter; blocked by the exported artifact.
