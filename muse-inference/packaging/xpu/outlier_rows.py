#!/usr/bin/env python3
"""List the verify rows with the largest max|dlogit| against plain greedy at the same (teacher-forced) context.

usage: outlier_rows.py plain.bin dflash.bin [top_n]
For each outlier: the verify's row count (the XMX tile width it ran on), the row index inside it, the position,
the error, the vocab id and values at the worst logit, and the plain top1-top2 gap.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import compare_logits as C

plain = C.plain_table(C.load(sys.argv[1]))
dfl = C.load(sys.argv[2])
top = int(sys.argv[3]) if len(sys.argv) > 3 else 8
valid, info, ptok = C.valid_rows(dfl, plain)
rows = []
for kind, pos, tok, lg in dfl:
    if kind != 1:
        continue
    for k in range(len(pos)):
        p = pos[k]
        if valid.get(p) is None or p not in plain or valid[p] is not lg[k] and not np.array_equal(valid[p], lg[k]):
            continue
        d = np.abs(plain[p].astype(np.float64) - lg[k])
        j = int(np.argmax(d))
        s = np.sort(plain[p])[::-1]
        rows.append((float(d[j]), len(pos), k, p, j, float(plain[p][j]), float(lg[k][j]), float(s[0] - s[1]), float(np.mean(d))))
rows.sort(reverse=True)
print(f"{len(rows)} verify rows compared; mean of row-max err {np.mean([r[0] for r in rows]):.3f}")
print("max|err|  verify_rows idx  pos  vocab  plain_logit  verify_logit  plain_gap  mean|err|")
for r in rows[:top]:
    print(f"{r[0]:7.3f}  {r[1]:5d} {r[2]:3d} {r[3]:5d} {r[4]:7d} {r[5]:11.3f} {r[6]:12.3f} {r[7]:9.3f} {r[8]:9.4f}")
by = {}
for r in rows:
    by.setdefault(r[1], []).append(r[0])
print("per verify row-count: n, mean max-err, max max-err")
for k in sorted(by):
    print(f"  rows {k:2d}: n {len(by[k]):4d} mean {np.mean(by[k]):.3f} max {np.max(by[k]):.3f}")
