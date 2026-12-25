#!/usr/bin/env python3
"""Exhaustive scan of every Q4_K super-block of model.ptn: are all eight 6-bit sub-scales == 1 (=> g256 QAT layout, one-plane W4A8 applicable)?
Output: per tensor eligibility list (JSON) + totals. usage: q4k_scan.py <hdr json from ptn> <model.ptn> <out json>   (run with python3 -I)"""
import json, sys, numpy as np
J = json.load(open(sys.argv[1])); base = J["base"]; H = J["H"]; p = sys.argv[2]; out = {}; tb = bad = 0
for k, t in H.items():
    if "original0" not in k or t["dtype"] != "U8" or len(t["shape"]) != 2 or t["shape"][1] % 144: continue
    R, C = t["shape"]; a, _ = t["data_offsets"]; mm = np.memmap(p, dtype=np.uint8, mode="r", offset=base + a, shape=(R, C)); nb = 0; nbad = 0
    for r0 in range(0, R, 512):
        blk = np.asarray(mm[r0:r0 + 512]).reshape(-1, 144); s = blk[:, 4:16].astype(np.uint8)
        sc = np.stack([s[:, j] & 63 if j < 4 else (s[:, j + 4] & 15) | ((s[:, j - 4] >> 6) << 4) for j in range(8)], 1)
        mn = np.stack([s[:, j + 4] & 63 if j < 4 else (s[:, j + 4] >> 4) | ((s[:, j] >> 6) << 4) for j in range(8)], 1)
        ok = (sc == 1).all(1) & (mn == mn[:, :1]).all(1); nb += len(blk); nbad += int((~ok).sum())
    out[k] = dict(shape=[R, C], blocks=nb, ineligible=nbad); tb += nb; bad += nbad
json.dump(dict(total_blocks=tb, ineligible_blocks=bad, tensors=out), open(sys.argv[3], "w"), indent=1)
print(f"{len(out)} tensors, {tb} super-blocks, ineligible (any sub-scale != 1 or unequal mins): {bad}; tensors with any ineligible block: {sum(1 for v in out.values() if v['ineligible'])}")
