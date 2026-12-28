# Phase 7 regression, baseline vs candidate (Round 10)
"Baseline" = main behaviour of the same engine binary / source with the feature off (the pinned engine tree is outside git; no separate pre-patch build was made - stated limitation). Each class: PASS / FAIL(env) / FAIL(impl).

## 1. Rewind guard (CellCache::rewind window guard) - candidate for main
* `tests/kv_random/rewind_guard_test.cpp` (targeted; slots 60, window 24, margin 12, sequence of 160 tokens, rewinds to 150/140/100/60/30):
  baseline (guard removed from cell_cache.cpp): 0 refused, **3 accepted-but-corrupting** (24 violations: "sliding attended set != window"); candidate: **3 refused, 0 violations**. PASS. The 2 shallow rewinds (inside the margin) are accepted by both.
* `kv_random_test` campaign (90 configs x 3000 ops, 11,673,324 checks): 0 violations for both baseline and candidate - the randomized test never rewinds beyond the margin, so it checks "guard does not break legal operation", not the guard itself (honest limitation; this is why the targeted test was added).
* E2E greedy (`reg7.sh` T1): DFlash+ring == DFlash+flat == plain ring on 3 prompts; plain flat differs from them on the 32K prompt (32,454 tokens; the 3rd listed prompt, NOT 16K) at char 63 (near-tie, FP16 summation order; Phase-1 doc measured 0.025-0.0375 logit margins for the same class). Class: numerical, not state corruption (not independently re-measured with logits here). NOTE it differs from the Phase-1 statement "DFlash+flat == plain flat" for this prompt set; treat as a near-tie flip, flagged as an open question, not a merge blocker.
## 2. Compute-buffer release rung - candidate for main
`reg7.sh` T2: fault-free vs `KV_FAULT_GROW=2/4` (plain greedy) and `=3` (DFlash greedy): ladder events 2/4/3 logged, generated text **byte-identical** to the fault-free run in all 3 cases. PASS (env unset = inert).
## 3. `-prefix_cache_entries 8` - config guidance
`pfx_regress.py`: greedy text identical with cache 0 and 8 for 3 requests sharing a 6K prefix; with cache 8 the 2nd/3rd request reuse 5,620 prompt tokens (cache 0: 0). PASS.
## Failures by class
FAIL(impl): 0. FAIL(env): 0 (no reruns needed). Open: plain-flat vs ring near-tie (numerical).

## Status of the main merge (2026-12-28)
Tag `r10-merge-candidate` = the merged state. `r10-verified-merge` is NOT set until the post-merge E2E regression (`reg7.sh ... run2`, run from main's files) has finished and its result is recorded here. Exclusion check by symbol/string grep over the full added content (w4a8, q4k_a8, ENABLE_GRAPH, command_graph, SYNC_MODE, copy_auto): only 2 hits, both prose (a "not merged" sentence in STATUS_MATRIX and a comment in ring_quality.sh naming a compare tool that is not in main) - no code.

### Post-merge E2E regression result (run from main's files, 2026-12-28)
`run2` failed at start-up for an environmental reason (SYCL allocation of 15.7 GB refused while a just-killed earlier run still held VRAM; zero turns produced, classed FAIL(env)) and was rerun once as `run3`: **all 10 rows identical to the pre-merge run1** (same text hashes: T1p flat ae2d5de5e4f9 / ring 4641cace53ca; T1d both 4641cace53ca; T2 plain 3x ae2d5de5e4f9 with ladder 0/2/4; T2 DFlash 2x 4641cace53ca with ladder 0/3; T3 identical, reuse 5,620). Runs are bit-stable. Evidence: `e2e_postmerge_run3_summary.txt`. The open near-tie (plain-flat vs others) is unchanged by the merge. Tag `r10-verified-merge` is set on this basis (targeted guard test + E2E regression both post-merge).

## Open near-tie CLOSED with logit evidence (the divergent prompt is the 32K one, 32,454 tokens)
`packaging/xpu/nearTie_analysis.py`, 4 arms (plain/DFlash x flat/ring), greedy, LOGIT_DUMP, `nearTie_logits_req3.txt`. First argmax divergence between plain-flat and plain-ring at input position 32,464 (11 identical-context steps before it).
* Contested tokens 24105 vs 373: plain-flat logits 18.1131 / 18.1085 (top-1 margin **0.0046**, picks 24105); plain-ring 18.1147 / 18.1282 (margin 0.0135, picks 373); DFlash-flat verify row 18.1042 / 18.1243 (0.0201, picks 373); DFlash-ring 18.1161 / 18.1502 (0.0342, picks 373).
* Scale of the numerical noise on identical contexts (11 steps before the divergence): flat-vs-ring KL mean 2.3e-4 (max 6.0e-4); max|dlogit| over the vocabulary 0.23 on average (max 0.30). The differences between the 4 arms on the two contested tokens are 0.002-0.02 and the whole top-1/top-2 margin is 0.005-0.034, i.e. **inside the measured noise** (an order of magnitude below it). Not systematic: DFlash-flat (flat layout) agrees with the ring arms, so the layout is not the cause; the odd one out is plain single-column decode (different reduction shape than the 8-column verify and the ring path).
* Verdict: FP16 summation-order near-tie, closed with evidence. It does not contradict the Phase-1 statement for the cases it measured (there the margins were 0.025-0.0375 and the pairs agreed); with a 0.005 margin any reduction-order change can flip the token. Greedy byte-equality between arms is therefore only expected when top-1 margins exceed ~0.3 logits.
