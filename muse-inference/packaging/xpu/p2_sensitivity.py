#!/usr/bin/env python3
"""Aggregate GGML_SYCL_W4A8_CHECK logs (local output error of the W4A8 path vs the stock path, per weight) into per-(layer, matrix) tables + heat map.
usage: p2_sensitivity.py <local_err.txt> <out dir> [prefix]"""
import re, sys, json, collections, statistics as st
import numpy as np
src, out = sys.argv[1:3]
T = ["q", "k", "v", "o", "ag", "gate", "up", "down"]; names = {"self_attn.q_proj": "q", "self_attn.k_proj": "k", "self_attn.v_proj": "v", "self_attn.o_proj": "o", "self_attn.gate": "ag", "mlp.gate": "gate", "mlp.up": "up", "mlp.down": "down"}
R = collections.defaultdict(list)
for l in open(src):
    m = re.search(r"name (\S+) M=(\d+) N=(\d+) rel_rmse ([\d.e+-]+) cos ([\d.]+) act_max_over_rms ([\d.]+) frac_blocks_gt8 ([\d.]+)", l)
    if not m: continue
    n = m[1]; mm = re.search(r"layers\.(\d+)", n); t = next((v for k, v in names.items() if k in n), None)
    if not mm or t is None:
        print("skipped", n); continue
    ly = int(mm[1])
    R[(ly, t)].append((float(m[4]), float(m[6]), float(m[7])))
L = 1 + max(k[0] for k in R); A = np.full((L, 8), np.nan); O = np.full((L, 8), np.nan); F = np.full((L, 8), np.nan)
for (ly, t), v in R.items():
    A[ly, T.index(t)] = np.mean([x[0] for x in v]); O[ly, T.index(t)] = np.mean([x[1] for x in v]); F[ly, T.index(t)] = np.mean([x[2] for x in v])
json.dump(dict(types=T, rel_rmse=np.nan_to_num(A).tolist(), act_max_over_rms=np.nan_to_num(O).tolist(), frac_blocks_gt8=np.nan_to_num(F).tolist()), open(f"{out}/local_sensitivity.json", "w"))
print("mean local rel_rmse by type:", {t: round(float(np.nanmean(A[:, i])) * 1e3, 2) for i, t in enumerate(T)}, "(x1e-3)")
print("mean act max/rms by type:", {t: round(float(np.nanmean(O[:, i])), 1) for i, t in enumerate(T)})
print("layers", L)
