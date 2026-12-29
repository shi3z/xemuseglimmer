# Round 11 Phase 1/2: multi-agent intelligence on 100 problems x [1] seeds

Problem-level clusters, cluster bootstrap 95% CI (10k), paired difference vs `single`, Holm-adjusted p over the method-vs-single tests. GPU-work proxy = prefill tokens x0.1 + generated tokens (an ESTIMATE, not measured GPU time). wall_s is measured under PAR-way problem concurrency (see `par` field) and is NOT an isolated latency.

| method | n | accuracy [95% CI] | paired vs single (diff [CI]) | p (raw) | p (Holm) | gen tokens/problem | prefill tok | GPU-work proxy |
|---|---|---|---|---|---|---|---|---|
| hier | 100 | 0.710 [0.620, 0.800] | +0.260 [+0.160, +0.360] | 0.0001 | 0.0012 | 8947 | 4804 | 9428 |
| extended_hi | 100 | 0.670 [0.580, 0.760] | +0.220 [+0.120, +0.320] | 0.0004 | 0.0028 | 5512 | 151 | 5528 |
| hier_nover | 100 | 0.670 [0.580, 0.760] | +0.220 [+0.110, +0.330] | 0.0001 | 0.0012 | 7034 | 2096 | 7243 |
| reflect | 100 | 0.670 [0.580, 0.760] | +0.220 [+0.130, +0.320] | 0.0001 | 0.0012 | 3447 | 1551 | 3603 |
| tree | 100 | 0.670 [0.580, 0.760] | +0.220 [+0.120, +0.320] | 0.0001 | 0.0012 | 7684 | 3150 | 7999 |
| debate | 100 | 0.630 [0.530, 0.720] | +0.180 [+0.090, +0.270] | 0.0002 | 0.0016 | 5059 | 1823 | 5241 |
| extended | 100 | 0.600 [0.500, 0.700] | +0.150 [+0.050, +0.250] | 0.0074 | 0.0444 | 3803 | 152 | 3818 |
| genver | 100 | 0.580 [0.480, 0.670] | +0.130 [+0.040, +0.230] | 0.0102 | 0.0510 | 3607 | 1809 | 3788 |
| repeat | 100 | 0.540 [0.440, 0.640] | +0.090 [+0.010, +0.170] | 0.0344 | 0.1376 | 4451 | 223 | 4474 |
| parallel | 100 | 0.490 [0.390, 0.590] | +0.040 [-0.040, +0.120] | 0.4256 | 1.0000 | 6155 | 585 | 6213 |
| specialists | 100 | 0.470 [0.370, 0.570] | +0.020 [-0.060, +0.100] | 0.7286 | 1.0000 | 4349 | 696 | 4418 |
| single | 100 | 0.450 [0.350, 0.550] | - | - | - | 1533 | 152 | 1548 |
| bestofn | 100 | 0.440 [0.340, 0.540] | -0.010 [-0.090, +0.070] | 0.8904 | 1.0000 | 6321 | 3077 | 6629 |

## Equal-token comparison against single-agent baselines
Each collaborative method is compared with the single-agent baseline whose mean generated tokens is closest (`single` = medium effort 1,800 cap; `extended` = high effort, 5,000 cap; `extended_hi` = xhigh effort, 9,000 cap; `repeat` = sequential retries). A collaborative gain is attributable to collaboration only if it exceeds the gain of the token-matched baseline.

| method | tokens | accuracy | closest single-agent baseline | its tokens | its accuracy | paired diff vs baseline [CI] | p (Holm) |
|---|---|---|---|---|---|---|---|
| bestofn | 6321 | 0.440 | extended_hi | 5512 | 0.670 | -0.230 [-0.350, -0.110] | 0.0018 |
| debate | 5059 | 0.630 | extended_hi | 5512 | 0.670 | -0.040 [-0.140, +0.060] | 1.0000 |
| genver | 3607 | 0.580 | extended | 3803 | 0.600 | -0.020 [-0.130, +0.090] | 1.0000 |
| hier | 8947 | 0.710 | extended_hi | 5512 | 0.670 | +0.040 [-0.060, +0.140] | 1.0000 |
| hier_nover | 7034 | 0.670 | extended_hi | 5512 | 0.670 | +0.000 [-0.100, +0.100] | 1.0000 |
| parallel | 6155 | 0.490 | extended_hi | 5512 | 0.670 | -0.180 [-0.300, -0.060] | 0.0160 |
| reflect | 3447 | 0.670 | extended | 3803 | 0.600 | +0.070 [-0.040, +0.180] | 1.0000 |
| specialists | 4349 | 0.470 | repeat | 4451 | 0.540 | -0.070 [-0.150, +0.000] | 0.5656 |
| tree | 7684 | 0.670 | extended_hi | 5512 | 0.670 | +0.000 [-0.100, +0.100] | 1.0000 |

## Mechanism metrics (Phase 2)
initial = accuracy of the first attempt; final = after collaboration; w2r / r2w = fraction of problems whose first attempt was wrong / right and whose final answer is right / wrong; pass@N = oracle: any initial candidate correct; allwrong-excess = P(all candidates wrong) / independent expectation (1-p)^N (>1 = errors are correlated); diversity = distinct behaviour signatures / candidates.

| method | initial | final | w2r | r2w | pass@N (oracle) | N cand | allwrong-excess | diversity |
|---|---|---|---|---|---|---|---|---|
| bestofn | 0.420 | 0.440 | 0.121 | 0.119 | 0.620 | 4.0 | 3.60 | 0.50 |
| debate | 0.520 | 0.630 | 0.333 | 0.096 | 0.600 | 2.0 | 1.48 | 0.72 |
| extended | 0.600 | 0.600 | 0.000 | 0.000 | - | 1 | - | - |
| extended_hi | 0.670 | 0.670 | 0.000 | 0.000 | - | 1 | - | - |
| genver | 0.460 | 0.580 | 0.241 | 0.022 | - | 1 | - | - |
| hier | 0.400 | 0.710 | 0.567 | 0.075 | 0.610 | 4.0 | 2.44 | 0.55 |
| hier_nover | 0.400 | 0.670 | 0.467 | 0.025 | 0.570 | 4.0 | 2.77 | 0.51 |
| parallel | 0.390 | 0.490 | 0.180 | 0.026 | 0.600 | 4.0 | 3.60 | 0.52 |
| reflect | 0.450 | 0.670 | 0.455 | 0.067 | - | 1 | - | - |
| repeat | 0.440 | 0.540 | 0.196 | 0.023 | - | 1 | - | - |
| single | 0.450 | 0.450 | 0.000 | 0.000 | - | 1 | - | - |
| specialists | 0.470 | 0.470 | 0.075 | 0.085 | 0.580 | 2.8 | 2.03 | 0.61 |
| tree | 0.500 | 0.670 | 0.400 | 0.060 | 0.600 | 3.5 | 3.05 | 0.59 |

## By category (accuracy)
| method | algo | files | invest | math | plan |
|---|---|---|---|---|---|
| bestofn | 0.70 | 0.55 | 0.25 | 0.40 | 0.30 |
| debate | 0.70 | 0.75 | 0.65 | 0.60 | 0.45 |
| extended | 0.65 | 0.70 | 0.25 | 0.60 | 0.80 |
| extended_hi | 0.70 | 0.75 | 0.40 | 0.60 | 0.90 |
| genver | 0.75 | 0.70 | 0.45 | 0.45 | 0.55 |
| hier | 0.80 | 0.70 | 0.85 | 0.50 | 0.70 |
| hier_nover | 0.80 | 0.70 | 0.85 | 0.55 | 0.45 |
| parallel | 0.80 | 0.50 | 0.30 | 0.35 | 0.50 |
| reflect | 0.75 | 0.70 | 0.75 | 0.55 | 0.60 |
| repeat | 0.75 | 0.60 | 0.55 | 0.35 | 0.45 |
| single | 0.70 | 0.55 | 0.30 | 0.40 | 0.30 |
| specialists | 0.75 | 0.50 | 0.45 | 0.35 | 0.30 |
| tree | 0.95 | 0.70 | 0.65 | 0.50 | 0.55 |
