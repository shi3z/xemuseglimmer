# Round 11 Phase 1/2: multi-agent intelligence on 100 problems x [1, 2] seeds

Problem-level clusters, cluster bootstrap 95% CI (10k), paired difference vs `single`, Holm-adjusted p over the method-vs-single tests. GPU-work proxy = prefill tokens x0.1 + generated tokens (an ESTIMATE, not measured GPU time). wall_s is measured under PAR-way problem concurrency (see `par` field) and is NOT an isolated latency.

| method | n | accuracy [95% CI] | paired vs single (diff [CI]) | p (raw) | p (Holm) | gen tokens/problem | prefill tok | GPU-work proxy |
|---|---|---|---|---|---|---|---|---|
| hier | 100 | 0.715 [0.635, 0.790] | +0.275 [+0.200, +0.350] | 0.0001 | 0.0012 | 8964 | 4783 | 9443 |
| extended_hi | 100 | 0.685 [0.600, 0.765] | +0.245 [+0.150, +0.340] | 0.0001 | 0.0012 | 5534 | 151 | 5549 |
| hier_nover | 100 | 0.685 [0.605, 0.765] | +0.245 [+0.165, +0.330] | 0.0001 | 0.0012 | 7024 | 2101 | 7235 |
| tree | 100 | 0.670 [0.590, 0.750] | +0.230 [+0.155, +0.310] | 0.0001 | 0.0012 | 7740 | 3207 | 8061 |
| reflect | 100 | 0.640 [0.555, 0.720] | +0.200 [+0.125, +0.280] | 0.0001 | 0.0012 | 3459 | 1582 | 3618 |
| debate | 100 | 0.625 [0.540, 0.710] | +0.185 [+0.110, +0.260] | 0.0001 | 0.0012 | 5053 | 1876 | 5240 |
| extended | 100 | 0.590 [0.505, 0.675] | +0.150 [+0.060, +0.235] | 0.0006 | 0.0036 | 3803 | 152 | 3818 |
| genver | 100 | 0.550 [0.470, 0.630] | +0.110 [+0.045, +0.175] | 0.0014 | 0.0070 | 3559 | 1732 | 3732 |
| repeat | 100 | 0.500 [0.405, 0.595] | +0.060 [-0.005, +0.125] | 0.0732 | 0.2928 | 4533 | 234 | 4557 |
| parallel | 100 | 0.495 [0.405, 0.585] | +0.055 [-0.010, +0.120] | 0.1148 | 0.3444 | 6168 | 585 | 6226 |
| specialists | 100 | 0.455 [0.365, 0.545] | +0.015 [-0.045, +0.075] | 0.6914 | 0.6914 | 4254 | 687 | 4323 |
| single | 100 | 0.440 [0.355, 0.525] | - | - | - | 1535 | 151 | 1550 |
| bestofn | 100 | 0.400 [0.315, 0.485] | -0.040 [-0.105, +0.025] | 0.2514 | 0.5028 | 6344 | 3075 | 6652 |

## Equal-token comparison against single-agent baselines
Each collaborative method is compared with the single-agent baseline whose mean generated tokens is closest (`single` = medium effort 1,800 cap; `extended` = high effort, 5,000 cap; `extended_hi` = xhigh effort, 9,000 cap; `repeat` = sequential retries). A collaborative gain is attributable to collaboration only if it exceeds the gain of the token-matched baseline.

| method | tokens | accuracy | closest single-agent baseline | its tokens | its accuracy | paired diff vs baseline [CI] | p (Holm) |
|---|---|---|---|---|---|---|---|
| bestofn | 6344 | 0.400 | extended_hi | 5534 | 0.685 | -0.285 [-0.380, -0.190] | 0.0009 |
| debate | 5053 | 0.625 | extended_hi | 5534 | 0.685 | -0.060 [-0.140, +0.020] | 0.9288 |
| genver | 3559 | 0.550 | extended | 3803 | 0.590 | -0.040 [-0.115, +0.035] | 1.0000 |
| hier | 8964 | 0.715 | extended_hi | 5534 | 0.685 | +0.030 [-0.055, +0.115] | 1.0000 |
| hier_nover | 7024 | 0.685 | extended_hi | 5534 | 0.685 | +0.000 [-0.085, +0.085] | 1.0000 |
| parallel | 6168 | 0.495 | extended_hi | 5534 | 0.685 | -0.190 [-0.285, -0.095] | 0.0016 |
| reflect | 3459 | 0.640 | extended | 3803 | 0.590 | +0.050 [-0.030, +0.130] | 1.0000 |
| specialists | 4254 | 0.455 | repeat | 4533 | 0.500 | -0.045 [-0.105, +0.010] | 0.9240 |
| tree | 7740 | 0.670 | extended_hi | 5534 | 0.685 | -0.015 [-0.105, +0.080] | 1.0000 |

## Mechanism metrics (Phase 2)
initial = accuracy of the first attempt; final = after collaboration; w2r / r2w = fraction of problems whose first attempt was wrong / right and whose final answer is right / wrong; pass@N = oracle: any initial candidate correct; allwrong-excess = P(all candidates wrong) / independent expectation (1-p)^N (>1 = errors are correlated); diversity = distinct behaviour signatures / candidates.

| method | initial | final | w2r | r2w | pass@N (oracle) | N cand | allwrong-excess | diversity |
|---|---|---|---|---|---|---|---|---|
| bestofn | 0.415 | 0.400 | 0.094 | 0.169 | 0.600 | 4.0 | 3.36 | 0.51 |
| debate | 0.455 | 0.625 | 0.376 | 0.077 | 0.530 | 2.0 | 1.46 | 0.70 |
| extended | 0.590 | 0.590 | 0.000 | 0.000 | - | 1 | - | - |
| extended_hi | 0.685 | 0.685 | 0.000 | 0.000 | - | 1 | - | - |
| genver | 0.430 | 0.550 | 0.228 | 0.023 | - | 1 | - | - |
| hier | 0.410 | 0.715 | 0.551 | 0.049 | 0.570 | 4.0 | 2.60 | 0.54 |
| hier_nover | 0.400 | 0.685 | 0.508 | 0.050 | 0.575 | 4.0 | 2.59 | 0.53 |
| parallel | 0.410 | 0.495 | 0.161 | 0.024 | 0.610 | 4.0 | 3.55 | 0.51 |
| reflect | 0.420 | 0.640 | 0.448 | 0.095 | - | 1 | - | - |
| repeat | 0.422 | 0.497 | 0.157 | 0.036 | - | 1 | - | - |
| single | 0.440 | 0.440 | 0.000 | 0.000 | - | 1 | - | - |
| specialists | 0.425 | 0.455 | 0.087 | 0.047 | 0.545 | 2.7 | 2.03 | 0.61 |
| tree | 0.515 | 0.670 | 0.381 | 0.058 | 0.645 | 3.6 | 3.12 | 0.58 |

## By category (accuracy)
| method | algo | files | invest | math | plan |
|---|---|---|---|---|---|
| bestofn | 0.65 | 0.50 | 0.20 | 0.42 | 0.23 |
| debate | 0.70 | 0.75 | 0.65 | 0.57 | 0.45 |
| extended | 0.62 | 0.75 | 0.20 | 0.57 | 0.80 |
| extended_hi | 0.70 | 0.78 | 0.42 | 0.60 | 0.93 |
| genver | 0.72 | 0.65 | 0.35 | 0.45 | 0.57 |
| hier | 0.82 | 0.72 | 0.82 | 0.55 | 0.65 |
| hier_nover | 0.80 | 0.75 | 0.82 | 0.53 | 0.53 |
| parallel | 0.78 | 0.53 | 0.28 | 0.38 | 0.53 |
| reflect | 0.72 | 0.70 | 0.62 | 0.55 | 0.60 |
| repeat | 0.75 | 0.57 | 0.38 | 0.38 | 0.42 |
| single | 0.70 | 0.53 | 0.33 | 0.40 | 0.25 |
| specialists | 0.72 | 0.50 | 0.33 | 0.40 | 0.33 |
| tree | 0.95 | 0.70 | 0.68 | 0.47 | 0.55 |
