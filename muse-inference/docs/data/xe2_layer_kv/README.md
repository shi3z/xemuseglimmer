# Layer-aware KV cache (Phase 1) - measured results, Arc Pro B60

Implementation: `packaging/xpu/patches/0018-layer-aware-kv/` (opt-in `KV_WIN_SLOTS`; unset = old flat layout = fallback).

## Design as built
- `CellCache` keeps its global cell table (logical positions, owners, forks, rewinds) unchanged and adds a **second, small windowed table** of `KV_WIN_SLOTS` rows used by the 39 sliding layers; the 13 global layers keep the flat table. Position ids, RoPE and the causal/window masks are still computed from logical positions (`pos_`), only the *physical row* of a windowed layer comes from the windowed table; the per-window `rows`/`mask` inputs already existed in the engine (one upload group per window), so **no re-export and no extra GPU copies**.
- A windowed slot is claimed per written token and freed when every owning sequence has moved more than `window + margin` positions past it (or on rewind / sequence removal). Slots are never overwritten while still readable, and `margin` (128) exceeds the deepest speculative rewind, so a rejected block can always be rolled back (the rows it needs were never evicted); rewinding frees the rejected block's own slots.
- Fork/capture: a clone copies owner bits of the windowed table too; a clone at `upto` is **refused** when the source has already evicted rows in `[upto-window+1, upto)` (the prefix cache then simply does not capture; nothing is wrong silently).
- Wraparound = slot reuse after eviction; the attention mask is built over slot indices from the position/owner arrays, so it is order independent. Requirement: `KV_WIN_SLOTS >= window + margin + largest step`; at 4096 slots the prefill chunk must be <= ~1.8K (we use 512), at 8192 chunk 2048 works. A smaller table makes the step fail with an error ("cell cache refused the step"), which is visible, not silent (seen: 4096 slots with chunk 2048 at 8-32K).

## Correctness (flat vs layer-aware, greedy, teacher-forced; `bench/ring_quality.sh`)
| test | rows | mean KL | p95 | max | top-1 |
|---|---|---|---|---|---|
| 7.6K + 2 other prompts, chunk 512, 4096 slots | 44 | 0.00014 | 0.00047 | 0.0011 | 100 % |
| 32K ctx, chunk 512 | 36 | 0.00015 | 0.00044 | 0.0006 | 97.2 % (1 near-tie flip) |
| 61K ctx, chunk 512 | 40 | 0.00010 | 0.00036 | 0.0005 | 100 % |
(The stock path differs from itself by 0.0005 KL under a different chunking; the layer-aware path changes only attention key order, hence KL ~1e-4.)
DFlash (greedy draft, n_draft 7) + prefix cache (capture at prompt end, restore + fork for 4 follow-up requests, one repeated request that hits the prefix cache with 61 ms prefill): **generated text identical to the flat layout** for all 5 requests (md5 of the text lines equal), accepted/proposed 240/973 vs 250/945 (rollbacks exercised each verify). `r_d_*.log`.

## Measured memory / speed (probabilistic DFlash n_draft 7, official sampling, 1 run per point, peak = drm fdinfo `drm-total-vram`, `lc_bench.py`; KV_TRACE gives allocated bytes)
| context | layout | peak VRAM GiB | target KV allocated MiB | draft KV MiB | decode tok/s | TTFT s | accept rate |
|---|---|---|---|---|---|---|---|
| 8K | flat | 19.99 | 160 | - | 29.5 | 11.0 | 0.16 |
| 8K | 8192 slots | 20.24 | 160 | | 26.1 | 11.7 | 0.14 |
| 16K | flat | 21.15 | | | 29.2 | 26.3 | 0.24 |
| 16K | 8192 slots | 20.50 | | | 32.4 | 27.7 | 0.21 |
| 32K | flat | 22.51 | 1820 | 700 | 16.6 | 62.1 | 0.14 |
| 32K | 8192 slots | 20.98 | | | 28.8 | 61.4 | 0.19 |
| 60K | flat | 23.25 | 3276 | 1380 | 13.5 | 157.9 | 0.19 |
| 60K | 8192 slots | 21.05 | | | 32.4 | 150.8 | 0.29 |
| 60K | **4096 slots (chunk 512)** | **20.66** | 1053 | 80 | 33.9 | 140 | 0.29 |
| 128K | stock flat | **out of memory** (`lc_kv_flat128.jsonl`) | | | | | |
| 128K | **4096 slots (chunk 512)** | **22.21** | 1937 | 80 | 27.6 | 385 | 0.30 |
Goals: 60K DFlash <= 22 GiB **reached (20.66 GiB)**; 128K DFlash inside 24 GB **reached (22.21 GiB, 127,920-token prompt)**. Peak VRAM at 60K dropped by 2.6 GiB; long-context decode improves 2.4x at 60K (13.5 -> 32.4/33.9 tok/s) because the 39 sliding layers now attend a <=4096-row table instead of 60K masked rows (verify 144 -> 94 ms, draft cost per cycle also falls because the draft model's sliding layers use the table: its KV 1380 -> 80 MiB). Prefill is unchanged to ~5-10 % faster (157.9 -> 150.8 s at 60K). The 8K 8192-slot point is 0.25 GiB larger than flat (the table is bigger than the context): use the layout above ~8K.
Active KV rows (measured counters at the end of the run, 1 KiB per row per layer): 60K - 61,895 global cells x 13 layers + up to 3,982 windowed slots x 39 layers = about 0.94 GiB read-live, vs the flat layout's 3.2 GiB allocated; the windowed table is purged lazily (it fills to its size then evicts every dead row), so its 4096 slots are the allocation. 128K: 128,473 cells; 4096/4096 windowed slots in use.
Not measured: workspace bytes separately (residual: peak - weights - KV; weights 15.7 + 2.3 GB are fixed), logit KL at 128K (the 128K run was a speed/memory run), multi-seed repetition of the decode numbers (single runs; the 8K-16K speed differences are inside the run-to-run noise seen elsewhere, about +-10 %).

## Update: prefix-cache pressure (found by the agent benchmark)
With `prefix_cache_entries 4` + capture slots, every checkpoint is another sequence that owns a full window (2,048 rows) of the windowed table; 4096 slots cannot hold the live session plus two or three captures, so the first version **refused the step** (0 tokens generated in the 8K/16K agent runs, `agent` configs 4/5 first attempt). Fixed in `cell_cache.cpp`: under pressure the table drops the windowed rows of the idle sequence that is furthest behind (usually an old prefix checkpoint) and marks it invalid - cloning from it or stepping it is then **refused**, never served with missing rows (the prefix cache then re-prefills, e.g. 12.2 s for the 7.7K base after a lost checkpoint). `KV_WIN_SLOTS=16384` (0.62 GiB for 39 layers) keeps about 7 windows and is what the agent benchmark uses.
