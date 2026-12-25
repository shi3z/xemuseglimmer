# Real-model same-prefix distribution test (Phase 2 of the probabilistic-DFlash work)

Question: does DFlash with probabilistic drafting (q-weighted rejection sampling) generate from the same distribution as plain sampling on the real model?
Design: one resident process per arm, the SAME prompt repeated 2000 times as new sessions (`MUSE_PROMPT_LIST`), official sampling (T=1.0, top_p=0.95, top_k=64), 4 new tokens, text of every request logged (`MUSE_LIST_PRINT`).
Arms: `plain` (no speculation), `plain2` (a second independent plain run = noise floor), `delta` (DFlash, deterministic draft, delta-q), `rs` (DFlash, probabilistic draft with q).
Prompts: `prompt_fruit.txt` (open-ended, 54 / 314 / 1037 distinct outcomes at 2/3/5 leading characters) and `prompt_code.txt` (almost deterministic: two outcomes).
Reproduce: `bench/dist_test.sh /data/xe2work <out dir> <prompt file> <tag> 2000 plain plain2 delta rs`, then `dist_stats.py <out dir> <tag> <leading chars>`.

Result (`stats.txt`): no arm differs from plain beyond the plain-vs-plain noise: chi-square p = 0.19-0.94 (rs: 0.52-0.94), permutation p = 0.46-0.99 for rs, TV distance of rs to plain equals the plain-vs-plain TV (e.g. 2 chars: 0.0719 vs plain2 0.0770, null 95th percentile 0.0895).
This is NOT proof of exactness: a non-rejection only bounds the effect. With 2000 samples per arm the prose test could detect (80% power) a shift of about 0.015 TV if the mass moves into a new outcome, the code test only a 0.043 change in one probability. Exactness itself rests on the proof plus the C++ sampler test (`bench/rs_cpp_test.cpp`, 300k samples per scenario, negative control with a 7% misreported q rejected); this experiment checks that the integration (prefix cache, graph shapes, KV commit/rollback, sampler, draft q) does not break it at those effect sizes.
Limits: only the first 4 generated tokens of two prompts; the first position is verified by the target alone, so deeper positions (where a draft token is accepted or rejected) are exercised only through the 2nd-4th tokens.
