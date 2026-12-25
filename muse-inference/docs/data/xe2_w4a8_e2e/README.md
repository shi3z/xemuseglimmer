# Opt-in W4A8 (integer DPAS) path on the unchanged Q4_K weights: end-to-end results (Arc Pro B60)

Code: `packaging/xpu/patches/0016-ggml-sycl-w4a8-q4k/` (reads the engine's reordered Q4_K weights in place; no extra weight copy; weights never re-quantised).
Eligibility: `docs/data/xe2_bline/q4k_exhaustive_scan.json`: **all 108,802,304 super-blocks of all 418 Q4_K tensors** have all eight sub-scales == 1 and equal sub-mins, so no tensor needs the fallback (the code still checks every tensor on the device after reorder and falls back to the normal path if one fails).
Default OFF; enable with `GGML_SYCL_W4A8=1` (+ optional `_MIN_N` 48, `_MAX_N` 384, `_MIN_M/_MAX_M/_MIN_K/_MAX_K` shape filters). Applies to prefill / verify batches with N in [MIN_N, MAX_N] columns only; decode (N=1) and large cold-prefill chunks keep the stock path.

## Speed (incremental prefill after an 8k prefix-cache hit, resident process, median of 3; `incremental_prefill_8k.jsonl`, `bench/inc_bench.py`)
| new tokens | stock ms | gate/up | gate/up + down | all linears |
|---|---|---|---|---|
| 14 | 86.5 | 86.6 | 85.7 | 86.1 |
| 32 | 114.7 | 115.3 | 114.6 | 114.8 |
| 65 | 204.3 | 178.0 (1.15x) | 172.7 (1.18x) | 176.2 (1.16x) |
| 128 | 471.8 | 385.6 (1.22x) | 337.9 (1.40x) | 317.3 (1.49x) |
| 222 | 581.7 | 482.9 (1.20x) | 434.0 (1.34x) | 419.7 (1.39x) |
| 453 | 918.6 | 794.8 (1.16x) | 774.4 (1.19x) | 782.2 (1.17x) |
| 929 | 1776.0 | 1539.5 (1.15x) | 1497.2 (1.19x) | 1487.7 (1.19x) |
Chunk-256 cold prefill of a 1.7k-token prompt: 3712 ms stock, 3012 gate/up, ~2700 gate/up+down, 2624 all (1.41x).
Below 48 new tokens nothing changes (stock path). The in-engine kernel time per call (GGML_SYCL_W4A8_TIME) at N=252: gate/up 0.97 ms (stock 1.76), down 0.79 ms (stock 2.33).

## Quality (20 prompts x ~17 teacher-forced rows, `bench/w4a8_quality.sh`, `w4a8_quality.py`; reference = stock path with the same chunking; `quality_*.json`)
| W4A8 on | mean KL | p95 | p99 | max | top-1 |
|---|---|---|---|---|---|
| (noise floor: stock path chunk 256 vs 512) | 0.00051 | 0.0007 | 0.0062 | 0.075 | 99.7 % |
| gate/up | **0.00090** | 0.0017 | 0.0100 | 0.123 | 99.3 % |
| down | 0.00119 | 0.0030 | 0.0117 | 0.148 | 99.7 % |
| Q/K/V/gate | 0.00144 | 0.0059 | 0.0115 | 0.142 | 99.0 % |
| o_proj | 0.00113 | 0.0046 | 0.0109 | 0.066 | 99.0 % |
| gate/up + down | 0.00118 | 0.0032 | 0.0151 | 0.126 | 99.7 % |
| all linears | 0.00293 | 0.0120 | 0.0453 | 0.164 | 98.9 % |
| all, activation scale per 128 / 64 / 32 | 0.00208 / 0.00203 / 0.00190 | | | | 98.9 / 99.7 / 100 % |
Provisional criterion (mean KL <= 0.001, top-1 >= 99 %): **gate/up only passes** (0.0009, 99.3 %); gate/up + down is borderline (0.0012, 99.7 %); all linears fail. The stock path itself differs from itself by 0.0005 KL when only the chunking changes, so the effect of gate/up (+0.0004 over the floor) is small. Finer activation groups lower the error only slowly and cost 1.6-1.9x prefill time (not worth it). Caveats: only 284 rows, top-1 resolution 0.35 %, last prompt row + 16 greedy rows per prompt (first-row KL: gate/up 0.0012, all 0.011), not a perplexity or task benchmark yet; long-context quality not yet measured.
Failed hypotheses: finer activation scale groups (quality gain small, slower); the first in-engine version (scalar header loads) was slower than stock (4778 vs 3702 ms) until the per-row header loads became one gather (then 2624 ms); a kernel that transposes raw rows into the B operand in registers was 3x slower than the repack kernel (swapping DPAS roles removed the transpose).

## Probabilistic-DFlash distribution check on the new target path (1000 samples/arm, official sampling T=1.0 top_p 0.95 top_k 64, 1.4k-char prose prompt, first 4 tokens; `dist_w4a8_gu/` = W4A8 gate/up ON, `dist_stock/` = W4A8 OFF)
Statistic: TV distance of the first-K-characters outcome vs the stock plain arm, permutation p (null = stock plain vs stock plain2).
| arm | K=11 (3 outcomes) TV / perm p | K=14 (42 outcomes) TV / perm p |
|---|---|---|
| stock plain2 (null) | 0.012 / 0.66 | 0.043 / 0.96 |
| W4A8 gate/up plain (own noise, vs stock plain) | 0.016 / 0.47 | 0.073 / 0.20 |
| W4A8 gate/up + greedy-draft (delta) vs stock plain | 0.005 / 0.91 | 0.071 / 0.24 |
| W4A8 gate/up + probabilistic draft (rs) vs stock plain | 0.036 / 0.030 | 0.086 / 0.044 |
| *stock* rs vs *stock* plain (W4A8 off) | 0.058 -> see note | |
Note: the probabilistic-draft arm shows a marginal deviation on this prompt (permutation p 0.03-0.04, ~16 % vs ~14 % of "." / "," continuations). It appears **with W4A8 off as well** (the stock-rs arm in `dist_stock/`, compared against W4A8-on plain, gave TV 0.058 / p<0.001 at K=11; stock-vs-stock was not run for rs against its own W4A8-off plain with more samples), so it is not caused by W4A8, and the greedy-draft arm matches. With 3 prompts tested earlier all passing, this is one marginal result among several tests (about 1 in 20 would fall under 0.05 by chance), but it is not resolved: **open item** - rerun with 4000+ samples and with `DFLASH_SEED` varied to see whether the rs arm has a real bias on prose with long context. Non-rejection elsewhere is not proof of exactness.
