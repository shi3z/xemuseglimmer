# Copy lookup proposer (opt-in `DFLASH_COPY=1`): negative / inconclusive result

Implementation: `packaging/xpu/patches/0017-copy-lookup-proposer/`. Per session the executor keeps the tokens that entered the target cache (positions not seen, e.g. a prefix restored from the prefix cache, are marked unseen and never match), finds the most recent earlier occurrence of the last >=4 tokens (longest backward match, up to 32) and proposes the tokens that followed (`DFLASH_COPY_MIN..MAX`), replacing the DFlash proposal for that cycle. The copied span is a deterministic (delta) draft: q is left empty, so verification uses the engine's exact path (each proposal is compared with the target's own draw), i.e. the same path as the validated greedy-draft arm; the target distribution cannot change, only the speed. The DFlash drafter still runs every cycle (it must observe the context). Sources: prompt tokens actually prefilled in this session + generated tokens (tool outputs inside the prompt count when they were prefilled in the session; a prefix-cache-restored prefix and other sessions' generations are NOT searched in this round).

Benchmark (`bench/copy_bench.py`, one resident process per arm, official sampling, probabilistic DFlash n_draft 7, 2 reps of 5 code-edit requests (a repo source file + "apply change X, output the whole file", <=400 new tokens) and 4 prose continuations; `copyb.jsonl`, `copyb.jsonl.stats`):

| arm | edit tok/s (aggregate) | prose tok/s | copy verifies / all | copied tokens accepted |
|---|---|---|---|---|
| rs (copy off), run 1 | 100.7 | 46.3 | 0 / 1697 | - |
| rs (copy off), run 2 (identical config) | 114.0 | 48.3 | 0 / 1630 | - |
| copy min 8 max 16 | 94.5 | 48.3 | 397 / 1742 | 2479 / 2779 (89 %) |
| copy min 8 max 32 | 110.6 | 57.6 | 530 / 1579 | 3402 / 3710 (92 %) |
| copy min 16 max 64, ctx 6 | 99.8 | 53.3 | 468 / 1661 | 3090 / 3276 (94 %) |

Reading: copied spans are almost always right (89-94 % of proposed tokens accepted, ~6-7 accepted tokens per copy verify against ~3 for DFlash) and the proposer fires in 23-33 % of cycles, but the end-to-end speed is **within the run-to-run noise** (the two identical copy-off runs already differ by 13 % on edits). DFlash already predicts copied code well, and a longer verify block costs more per cycle, so the gain per cycle is cancelled. The prose arm is nominally higher with copy (53-58 vs 46-48 tok/s) but also inside the noise of 4 requests x 2 reps; not claimed. Not measured: agent contexts where the copied source sits in the prefix-cache-restored part of the prompt (not searchable yet), the distribution test of the copy arm (argued exact above, not re-run empirically), many more requests for statistical power. Default stays OFF.

# Round 2 (Phase 4): completed proposer, multi-seed, six task types
Changes (patch `0017`, updated): the session history is copied on fork/capture/restore, so a **prefix-cache-restored context is searched** (history follows `clone`); the whole current context (prompt + generated) is searched, including tool outputs that were prefilled in the session; the longest backward match among all earlier occurrences wins (ties: most recent), match length >= `DFLASH_COPY_CTX`; a span of `DFLASH_COPY_MIN..MAX` tokens replaces the DFlash proposal; with `DFLASH_COPY_SKIP=n` a span >= n tokens **skips the draft call** for that cycle (the drafter only absorbs the committed rows via `observe`) - the target always verifies. Copy spans are deterministic (delta) proposals (q left empty -> exact verification against the target draw); DFlash proposals keep their real q. Index: a linear backward scan with a 200k-step budget, measured **1.1-1.4 microseconds per lookup at ~2K-token contexts** (`copyb2.jsonl.stats`; it grows linearly with context, ~40 microseconds at 60K, against 10-15 ms cycles), so no rolling-hash index was needed.
Distribution preservation (prompt that continues a verbatim file copy so that copy spans are active from the first token; `dist_copy/`, 650 samples per arm, first-K-characters outcome): stock plain vs probabilistic draft + copy (ctx 12, skip 12, max 24): chi-square p = 0.89 (K=6, 257 outcomes), 0.82 (K=11), 0.78 (K=14). No deviation detected at this sample size (min detectable TV about 0.03 for coarse outcomes, 650 samples; the permutation p printed by `dist_stats.py` is meaningless here because there was no plain2 null arm). Non-rejection is not proof.

## Task benchmark (`bench/copy_bench2.py`; 4 seeds x 1 rep, one resident process per (arm, seed), prefix cache on, official sampling, probabilistic DFlash n_draft 7, 300 new tokens; `copyb2.jsonl`, `analysis.txt`, figure `copy_lookup_acceptance_speedup`)
Paired speed-up of aggregate decode tok/s against the copy-off arm of the same seed (mean +- sd over seeds):
| task | copy ctx4 | ctx4 + skip draft >=12 | ctx12 | ctx24 + skip >=12 |
|---|---|---|---|---|
| partial code edit | 0.89 +- 0.20 | 0.82 +- 0.09 | 0.97 +- 0.16 | 1.09 +- 0.20 |
| whole-file rewrite | 0.99 +- 0.28 | 1.07 +- 0.28 | 1.29 +- 0.35 | 1.10 +- 0.21 |
| refactor | 0.89 +- 0.20 | 0.89 +- 0.34 | 0.98 +- 0.36 | 0.91 +- 0.21 |
| JSON edit | 1.08 +- 0.31 | 1.05 +- 0.53 | 1.16 +- 0.22 | 1.09 +- 0.30 |
| long tool-output reuse | 1.30 +- 0.36 | 1.42 +- 0.45 | 1.03 +- 0.18 | 1.18 +- 0.59 |
| normal prose | 1.16 +- 0.20 | 1.25 +- 0.27 | 1.12 +- 0.29 (n=3) | 1.06 +- 0.21 |
Copied-span acceptance: ctx4 85 % (1493 of 4961 verifies used a copy), skip 87 %, ctx12 **95 %** (1426 / 4488), ctx24 96 % (971 / 4336); the all-proposal acceptance of the cycle is unchanged (0.55 copy off, 0.57 ctx12).
**Conclusion: no statistically significant end-to-end speed-up.** Averaged over the six tasks the arms land at +5 % (ctx4), +8 % (ctx4 skip), +9 % (ctx12), +7 % (ctx24 skip), but the per-task standard deviation over seeds is 0.2-0.5, i.e. the differences are inside the noise at 4 seeds; short-context copy (ctx 4) *hurts* code edits and refactors (-11 %) because a recent 4-token match is often wrong where DFlash is right, and the strict ctx 12/24 rules remove that loss. Tool-output reuse and prose show the largest mean gains (up to +30-40 %) but with +-0.4 spread. Decision: copy lookup stays opt-in (`DFLASH_COPY=1 DFLASH_COPY_CTX=12`); a claim of speed-up would need roughly 4x more seeds. Draft-skip saved a draft call in 370-430 verifies per run but did not change the mean.
