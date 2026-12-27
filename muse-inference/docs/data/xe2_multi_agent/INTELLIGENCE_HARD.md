# Round 10, Phase 2: multi-agent intelligence on difficulty-calibrated problems (pilot)

Replaces the saturated study in `INTELLIGENCE.md` (single agent 92-97.5%: no effect could be seen).

## Suite (`bench/mh_tasks.py`, driver `bench/ma_hard.py`, analysis `mh_plots.py`)
Seven programmatically verified categories: math (digit-constrained counting, modular recurrences, constrained permutations), algorithm design (6 spec families with hidden tests incl. edge cases, 12 hidden cases), multi-file code fix (4 modules, 1-3 interacting defects, graded by a test-suite run), bug investigation with distractors (find the one mutated line), long-document multi-fact synthesis, contradictory sources (memo chains with drafts, retractions, relative amendments), planning (lights-out, graded by a simulator). Tune split and final split use disjoint seed spaces; problems are generated, not hand-written; no prompt was tuned on the final split.
Calibration (single agent, tune split, 63+36 problems): long-document and contradiction tasks stay at **100% even at the hardest generator level** (this model is very strong at retrieval and rule following), so they are kept only as 2+2 control problems; math 44%, algorithm 56%, files 44%, investigation 33%, planning 11% (levels 0-2). The final pilot set is 24 problems: 4 each of math/algo/files/invest/plan across levels, plus 2 long-doc and 2 contradiction controls. Single-agent accuracy on it: **50% (seed 1) and 42% (seed 2)**, inside the 30-60% target.
Honest limit: **24 problems, 2 seeds** (11 methods x 1 seed, 6 methods x 2 seeds), not the 100-problem target; the two seeds re-run the same problems with different sampling seeds, so the 48 pairs are not independent problems.

## Methods (N=3 branches unless stated; all calls T=1.0, top-p 0.95, top-k 64, different seed per call)
single; extended (reasoning effort high, up to 5000 tokens); repeat (sequential retries until an agent-visible check passes or two answers agree); parallel (3 independent samples + execution/behaviour voting); bestofn (3 samples scored by an LLM judge); genver (generator + reviewer with execution feedback, up to 2 repair rounds); debate (2 proposers + critic + reviser); hier (3 workers with different approaches, **each worker's result checked by a checker agent before aggregation**) and hier_nover (same without the checker); specialists (router rates difficulty, group size 2-3, role-specific agents); tree (3 distinct hypotheses, expansion, scoring, refinement of the top 2 with execution check).

## Results (`hard_s12_table.md` 2 seeds, `hard_s1_table.md` 1 seed all 11 methods)
| method | acc, 2 seeds (n=48) | paired vs single (wins/losses, exact McNemar, uncorrected) | tokens/problem | wall s/problem |
|---|---|---|---|---|
| single | 46% [33,60] | - | 1442 | 63 |
| genver | 60% | 9/2, p=0.07 | 3112 | 144 |
| parallel (3) | 67% | 11/1, p=0.01 | 4356 | 76 |
| tree | 69% | 14/3, p=0.01 | 5817 | 144 |
| debate | 75% [61,85] | 15/1, p<0.01 | 4821 | 161 |
| hier_nover | 75% [61,85] | 15/1, p<0.01 | 5035 | 112 |
Seed 1 only (24 problems): extended 58% (3686 tokens, 162 s), repeat 50% (3472), bestofn 50% (4446), specialists 50% (3859), hier (with mid-verification) 71% (6558).

## What can and cannot be concluded
* **Speed is not intelligence, and extra samples are not intelligence.** Every method that draws several independent attempts and then selects or reconciles them beat a single attempt by 15-29 points at 2-4x the tokens (p<0.01 uncorrected for 5 comparisons; Bonferroni threshold 0.01 so parallel/tree are borderline, debate and hier_nover clear it; the pairs share 24 problems, so these p-values are optimistic).
* **At equal generated tokens a single agent is the best choice below ~2k tokens/problem; above ~4-5k tokens the multi-attempt methods overtake it** (right panel of the token figure). Reasoning effort "high" on one agent (3.7k tokens) gave only 58% (seed 1), below debate/hier/tree at 4.8-5.8k tokens, i.e. the gain is not just from spending more tokens, but one seed and 24 problems cannot separate them statistically.
* **At equal wall-clock** parallel sampling is the efficient choice on this engine: batched decode makes 3 samples cost about 1.2x the wall time of one (76 s vs 63 s) for +21 points. Debate/hierarchical cost 1.8-2.5x the wall time.
* **Not supported by the data:** best-of-N with an LLM judge (50%, no gain: the judge cannot rank candidates), specialist groups (50%), repeated sequential attempts (50%), and **intermediate verification against error propagation**: hier with checker 71% vs without 75% (seed 1), so the checker did not help and removed some correct solutions. Hypothesis-tree search was not better than plain parallel sampling (69% vs 67%) at 1.3x the tokens.
* **Failure recovery** (first attempt wrong -> final right): debate 16/27, tree 13/24, hier_nover 12/24, genver 5/24, parallel 3/19, single 0/26 (the "first attempt" is the first sample of the same run, so this counts rescue by selection as well).
* The GPU-compute budget is an estimate (prompt tokens x0.1 + generated tokens, from the measured ~12x decode/prefill cost ratio), not a measurement.
Next steps that would make this a real study: >=100 problems, >=3 seeds with problem-level clustered tests, equal-token single-agent baselines (single with a larger generation budget at matched tokens), and a harder retrieval/contradiction tier (the current ones are saturated).
