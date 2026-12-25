#!/usr/bin/env python3
"""Lightweight rank-wise score correction: q'_r  ∝  q_r * exp(b_r) over the candidates sorted by q (16 free parameters, optionally per class).
Fit on SEARCH prompts by coordinate ascent on the mean row acceptance sum_c min(p_c, q'_c); report on disjoint EVAL prompts. Uses only (q, p) of rows
without their accept outcomes. usage: qcal_rank.py <dump dir> <out json>"""
import json, os, sys, numpy as np
D, OUT = sys.argv[1:3]
SEARCH = "code0 code1 code2 json0 json1 math0 math1 prose0 prose1 prose2".split(); EVAL = "code3 code4 code5 json2 json3 math2 math3 prose3 prose4 prose5".split()
def load(tags, cl, maxpos=7):
    Q, P = [], []
    for t in tags:
        if not t.startswith(cl) or not os.path.exists(f"{D}/{t}.q"): continue
        for l in open(f"{D}/{t}.q"):
            a, b = l.split("|"); f = a.split()
            if int(f[0]) >= maxpos: continue
            v = np.array(f[3:], float).reshape(-1, 3); ids = v[:, 0].astype(int)
            if len(set(ids)) != len(ids): continue
            o = np.argsort(-v[:, 1], kind="stable"); Q.append(v[o, 1]); P.append(v[o, 2])
    return np.array(Q), np.array(P)
def acc(Q, P, b): w = Q * np.exp(b); w /= w.sum(1, keepdims=True); return np.minimum(P, w).sum(1)
def fit(Q, P, sweeps=6):
    b = np.zeros(16); best = acc(Q, P, b).mean()
    for _ in range(sweeps):
        for r in range(16):
            for d in (-1.0, -0.5, -0.25, -0.1, 0.1, 0.25, 0.5, 1.0):
                b2 = b.copy(); b2[r] += d; s = acc(Q, P, b2).mean()
                if s > best + 1e-6: best, b = s, b2
    return b
res = {}
for cl in ("code", "json", "math", "prose", "ALL"):
    cls = ("code", "json", "math", "prose") if cl == "ALL" else (cl,)
    Qs = [load(SEARCH, c) for c in cls]; Qe = [load(EVAL, c) for c in cls]
    Qs_, Ps_ = np.vstack([q for q, p in Qs]), np.vstack([p for q, p in Qs]); Qe_, Pe_ = np.vstack([q for q, p in Qe]), np.vstack([p for q, p in Qe])
    b = fit(Qs_, Ps_); base = acc(Qe_, Pe_, np.zeros(16)); new = acc(Qe_, Pe_, b); d = new - base
    res[cl] = {"b": b.round(3).tolist(), "eval_base": float(base.mean()), "eval_corrected": float(new.mean()), "gain": float(d.mean()), "gain_se": float(d.std() / np.sqrt(len(d))), "rows": int(len(d))}
    print(cl, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res[cl].items() if k != "b"}, "b[0:6]", b[:6].round(2))
json.dump(res, open(OUT, "w"), indent=1)
