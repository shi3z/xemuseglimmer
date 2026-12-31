# Round 11 Phase 1 record: seeds 1+2 (100 problems x 13 methods), including what did not work
Data: `docs/data/xe2_multi_agent_r11/mh11_s1.jsonl`, `mh11_s2.jsonl`; analysis `mh11_s12_analysis.md` (`packaging/xpu/mh11_analysis.py`). Protocol: `docs/PROTOCOL_round11.md`. Seed 3 is running and is not included. repeat has 99/100 rows in seed 2 (one problem missing).

## Metrics and scoring (defined before the preliminary scoring)
- Accuracy: fraction correct by the fixed per-category checkers in `ma_hard.py`; per problem = mean over seeds; CI = cluster bootstrap over problems (10k); paired differences with Holm correction.
- Time: `wall_s` is recorded but measured under PAR-way problem concurrency, so it is NOT an isolated latency and is not used for claims. Cost is reported as generated tokens, prefill tokens and a GPU-work proxy (prefill x0.1 + generated; an ESTIMATE).
- Shared-memory (KV sharing) use: NOT measured in this phase. Prefill tokens per problem are the only indirect indicator of sharing. VRAM/KV occupancy per method was not recorded; a proper measurement belongs to Phase 4.
- Ceiling/floor check (preliminary scoring = seeds 1+2): single 0.44, best method 0.715, so no ceiling at either end of the method range (the earlier suite had single at 92-97.5% and was invalid). Per-problem single accuracy: 47% never solved, 18% mixed, 35% always solved; the "never" group is a floor for methods that cannot add knowledge, so effects are measured on roughly half of the problems.

## Result (seeds 1+2, accuracy [95% CI], generated tokens/problem)
hier 0.715 [0.635,0.790] 8,964 | extended_hi (single, xhigh effort) 0.685 [0.600,0.765] 5,534 | hier_nover 0.685 7,024 | tree 0.670 7,740 | reflect 0.640 3,459 | debate 0.625 [0.540,0.710] 5,053 | extended 0.590 3,803 | genver 0.550 3,559 | repeat 0.500 4,533 | parallel 0.495 6,168 | specialists 0.455 4,254 | single 0.440 [0.355,0.525] 1,535 | bestofn 0.400 6,344.
Seed agreement per problem (seed1 vs seed2): single 0.82, extended 0.82, parallel 0.87, debate 0.81; accuracies differ by <= 2 pt.

## What this supports and what it does not
- Supported: every collaborative method except parallel/specialists/bestofn beats `single` (+18 to +28 pt, Holm p <= 0.0012).
- NOT supported: that collaboration is "smarter" than just thinking longer. A single agent at xhigh effort (5.5K tokens) matches debate, tree and hier_nover; hier vs extended_hi is +3 pt, inside the CI. The pilot's 75% for debate/hier was not reproduced (debate 62.5%, hier 71.5%).
- Efficiency: `reflect` reaches 0.64 at ~3.5K tokens (about 2.3x single's tokens).

## Hypotheses that failed or were rejected
- "Parallel sampling + vote helps": parallel 0.495 is not different from single (+5.5 pt, Holm p 0.34) and is 19 pt below a token-matched single.
- "Best-of-N with a judge helps": bestofn 0.400 <= single.
- "Role specialists help": specialists 0.455, no gain.
- "Generate-then-verify (genver) helps at equal tokens": 0.550 vs extended 0.590 at similar tokens; no gain over longer thinking.
- "Repeat attempts": 0.500 at 4.5K tokens, below extended (0.590 at 3.8K).
- Earlier suite design (single 92-97.5%): invalid (ceiling); replaced by this suite.
- Difficulty labels 0/1/2 as a difficulty scale: not monotone with measured accuracy (0.45/0.32/0.61); stratify by measured single accuracy instead.

## Open before conclusions
Seed 3; per-problem breakdown to see whether gains concentrate in a few problems (overfitting check); equal-wall-clock and equal-GPU-compute comparisons (needs isolated timing); shared-memory measurements (Phase 4).
