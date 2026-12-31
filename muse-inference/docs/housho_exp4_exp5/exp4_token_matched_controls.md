# Exp 4 (effect of "sleep"): token-matched control design (draft by Hayami Hikaru, 2026-12-31)
Basis: Round 11 Phase 1 (`docs/REPORT_round11_phase1_seeds12.md`): a single agent given more thinking tokens (0.685 at 5.5K tokens) matched debate/tree/hier_nover; the apparent gain of collaboration was mostly the extra tokens. The same trap applies to "sleep": any gain must be compared with the same budget spent on plain retry/reflection.

## Arms (all on the same problems, same model, same sampling, same seeds)
- A0 no sleep, no extra budget (floor).
- A1 sleep (the mechanism under test).
- A2 token-matched plain retry: the budget of A1 (sleep-phase generated + prefill tokens) is given to extra independent attempts (repeat) with the answer rule fixed in advance.
- A3 token-matched self-reflection: same budget, spent on critique-and-revise of the A0 answer.
- A4 token-matched extended thinking: same budget given as a higher single-pass thinking cap.
- A5 sleep with the memory content shuffled/ablated (isolates "content" from "extra compute").
## Matching rule
- Match on generated tokens AND report prefill tokens separately (prefill is cheaper; use a stated weight, e.g. 0.1, as a sensitivity parameter, not a fact). Also report wall-clock and GPU-compute separately; do not claim a match on one while reporting another.
- Budget is per problem. Because the sleep arm's token use varies by problem, set each control's cap to the sleep arm's measured spend for that problem (paired), or the arm's mean with a recorded deviation. Pre-register which.
## Analysis
- Unit = problem (cluster); cluster bootstrap CI on paired differences; Holm correction over arms.
- Stratify by measured single-agent difficulty (never/sometimes/always solved), not by labels.
- Check: seed agreement per problem; per-problem breakdown to detect gains driven by a few problems; grading fixed before running; a ceiling/floor check (our earlier suite with single at 92-97.5% was invalid).
- Claim "sleep helps" only if A1 > max(A2, A3, A4) with CI excluding 0 after correction. If A1 ~ A4, the supported statement is "more compute helps".
## Pitfalls seen
- The sleep arm's leftover context can carry the answer (leakage) — check that test problems are not in sleep material.
- Sampled runs are not byte-reproducible; use several seeds.
