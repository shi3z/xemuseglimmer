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
