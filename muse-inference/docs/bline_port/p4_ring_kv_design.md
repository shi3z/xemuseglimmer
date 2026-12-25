# P4: sliding-window KV as a ring buffer under the DFlash cell cache (design, not yet implemented)

## Where the 23.25 GiB at 60K goes (from `docs/data/xe2_spec/p4_vram.json`)
- 8K context: 19.99 GiB (DFlash).  60K: 23.25 GiB.  The 3.26 GiB difference is KV (52 KB/row f16 x 52 layers' worth, plus growth slack).
- 39 of the 52 layers are sliding-window (2048) but the batched `GgmlCellCache` (`ggml_cell_cache`, `GgmlCache.cpp`: `ring_rows = {0,...}`) stores **every layer over all cells**; the window only narrows the mask (`CellCache::build_mask_row`). So 75 % of the 60K KV bytes (about 2.4 GiB, 6.0 GiB at 128K) are never read.
- The single-sequence cache (`GgmlSequenceCache`) already rings window layers (`ring_rows()`), but DFlash requires the cell cache (`checked_sequence` throws for DFlash geometry).

## What already exists in the engine (so a ring needs no program re-export)
`GraphBuilder::lower_update_and_attend` (`GgmlLowerAttention.cpp`) already builds **one rows-input and one mask-input per distinct window** (`kv_cache.rows.w<window>`, `kv_cache.mask.w<window>`), takes `keys = k_cache->ne[1]` for ring layers, and `CellCache::place_step(layer, ...)` returns a step memoised **per window** (`step_for(window)`). So the exported graph, the lowering and the per-window upload path already accept different row indices and masks for window layers. What is missing is only on the cache side:
1. `GgmlCellCache` must allocate `R = window + max_step_tokens` rows for window layers (pool `ring_rows` > 0).
2. `CellCache::step_for(window>0)` must return, for the written tokens, **slot** indices (not cell indices) and a mask over the R slots.

## The hard part: slots are not cells when sequences share cells
Cells are shared across sequences (fork = second owner bit; prefix-cache captures are extra sequences owning the same cells). A per-position ring (`slot = pos % R`) is correct for one sequence only; two sequences with different histories sharing one pooled ring collide, and a prefix capture needs the last `window` rows of every window layer to be *preserved*, not overwritten, while decoding continues. Options:
- (a) Ring only when the cache holds a single live sequence plus captures taken **by copying the last `window` rows out of the ring** into a side buffer (2048 rows x 39 layers x 512 B = 41 MiB per capture); restore copies them back. Needs a device copy op at capture/restore and a rewrite of fork semantics for windowed layers.
- (b) Per-layer cell table: windowed layers get their own free-list over R slots; a cell's windowed slot is allocated when written and freed when the position leaves every owner's window. Preserves fork/COW semantics, needs `CellCache` to carry two cell id spaces (global and windowed) and `rewind` to restore the freed windowed slots (the reason it is not trivial: a rewind of a rejected speculative block must bring back *older* rows that the rejected block may have overwritten; a ring with R >= window + n_draft + 1 slack never overwrites rows still inside the window of the committed frontier, which is why R needs the step-size slack).
- Speculative rollback consistency requirement (derived): with R = window + (largest verify block) + 1, the rows overwritten by a block of length L at positions p..p+L-1 are the rows of positions p-R..p+L-1-R, all older than p+L-1-window+... i.e. outside the window of every position <= p-1 that can still be re-queried after a rewind to p. So rewinding to p never needs an overwritten row. This must be asserted in a test (rewind after full-block rejection, compare logits with a fresh run).

## Expected saving (arithmetic, not measured)
| context | flat KV (13+39 layers) | ring window layers | saving |
|---|---|---|---|
| 60K | ~3.1 GiB (+ growth slack) | 13 layers flat 0.78 GiB + 39 x 2.6K rows = 0.26 GiB | ~2.1 GiB, 23.25 -> ~21.1 GiB |
| 128K | ~6.5 GiB | 1.6 + 0.26 GiB | ~4.6 GiB |

## Status / decision
Not implemented in this round: it changes cache ownership semantics (b) or snapshot handling (a) and needs the rollback test above before it can touch the agent path; the work was prioritised after the W4A8 and copy-lookup measurements. Cheaper memory levers measured/identified first: KV growth slack (`KV_GROWTH`), prefill chunk size (`MUSE_MAX_STEP_TOKENS=512` at 60K), freeing the prefill workspace after prefill.
