# Phase 7: does multi-agent orchestration make the model solve more problems? (round 9)

Setup: Muse-Glimmer-1.5-30B Q4_K, one B60, official sampling (T=1.0, top-p 0.95, top-k 64), `ma_intel.py`, up to 8 requests decoded together (shared 8K context prefix, prefix cache). Task types: code fix, math, multi-document synthesis, bug investigation, long-context reasoning; each with an automatic checker. Strategies: single; flat k-way majority vote; hierarchical (planner + workers + reducer); hypothesis generation + verification; debate + critic + revision; dynamic specialist groups. One run per task (seed 1), reasoning effort *medium* (25 tasks) and *low* (40 tasks). Raw: `intel_medium.jsonl`, `intel_low.jsonl`; summaries `intel_*.json`.

| strategy | medium: acc (n=25) | tok/task | s/task | low: acc (n=40) | tok/task | s/task |
|---|---|---|---|---|---|---|
| single | 92% | 276 | 13.1 | 97.5% | 104 | 5.8 |
| flat k=2 / 4 / 8 | 92 / 96 / 96% | 548 / 1043 / 2140 | 14.8 / 19.4 / 31.3 | (k=4) 97.5% | 457 | 12.1 |
| hierarchical | 96% | 1103 | 32.4 | 97.5% | 553 | 23.5 |
| hypothesis+verify | 92% | 560 | 21.5 | 97.5% | 392 | 14.6 |
| debate+critic+revision | 96% | 1109 | 41.6 | 97.5% | 593 | 26.3 |
| specialists | 96% | 790 | 18.9 | 97.5% | 370 | 12.2 |

**Result: no measurable problem-solving gain.** All differences are 0-1 task out of 25/40 and every 95% Wilson interval overlaps (e.g. 92% [75,98] vs 96% [80,99]). In both suites the *same single task* (a code-fix item) fails under every strategy, so it is a hard item the strategies do not fix, and the task set is at ceiling for this model (single agent already 92-97.5%). What multi-agent did buy is *wall-clock efficiency of batching*: flat k=4 produces 3.8x the tokens of a single agent in only 1.5x (medium) / 2.1x (low) the wall time. Equal-token and equal-wall-clock views are in `agent_intelligence_vs_token_budget_*` and `..._vs_wallclock_budget_*`; at equal tokens a single agent is the cheapest point and nothing beats it; at equal wall-clock flat k=4 and specialists are the only cheap alternatives, with no accuracy difference. A harder task set (single-agent accuracy ~50-70%) and several repeats would be needed to see a real effect; that was not done (decode-bound budget: each full sweep is ~1.5-3 h on this GPU). Speed gains and problem-solving gains are therefore separated: the first is real (Phase 2), the second is not shown.
