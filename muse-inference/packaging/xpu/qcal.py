#!/usr/bin/env python3
"""Offline calibration of the DFlash2 proposal temperature q_tau using the DFLASH_QDUMP rows (written with tau_q = 1, T = 1, top_p .95, top_k 64).
Each row: block position i, context frontier, proposed token, then 16 x (candidate id, q, target p) and the target mass outside the candidates.
No accept/reject outcome is stored, so any q re-parameterisation is scored purely as the acceptance probability sum_c min(p_c, q_c) of the row.
Fit on the SEARCH prompts, report on the held-out EVAL prompts (disjoint). usage: qcal.py <dump dir> <out json> """
import glob, json, math, os, sys, numpy as np
D, OUT = sys.argv[1:3]
SEARCH = "code0 code1 code2 json0 json1 math0 math1 prose0 prose1 prose2".split(); EVAL = "code3 code4 code5 json2 json3 math2 math3 prose3 prose4 prose5".split()
def load(tag):
    R = []
    for l in open(f"{D}/{tag}.q"):
        a, b = l.split("|"); f = a.split(); i, fr, tok = int(f[0]), int(f[1]), int(f[2]); v = np.array(f[3:], float).reshape(-1, 3)
        R.append((i, fr, tok, v[:, 0].astype(int), v[:, 1], v[:, 2]))
    return R
def agg(ids, x):   # aggregate duplicate candidate ids (token-level mass)
    u, inv = np.unique(ids, return_inverse=True); return u, np.bincount(inv, weights=x)
def acc(row, tau_fn):
    i, fr, tok, ids, q, p = row; lq = np.log(np.maximum(q, 1e-30))
    tau = tau_fn(i, lq, fr); w = np.exp((lq - lq.max()) / tau); qt = w / w.sum()
    u, qa = agg(ids, qt); _, pa = agg(ids, p); return float(np.minimum(pa, qa).sum())
def ent(lq): q = np.exp(lq); q /= q.sum(); return float(-(q * np.log(np.maximum(q, 1e-30))).sum() / math.log(len(q)))
def margin(lq): s = np.sort(lq)[::-1]; return float(s[0] - s[1])
FAMILIES = {
  "fixed":    lambda: [(f"tau={t}", (lambda t: lambda i, lq, fr: t)(t)) for t in (0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0, 3.0)],
  "position": lambda: [(f"tau0={t0},g={g}", (lambda t0, g: lambda i, lq, fr: t0 * g ** i)(t0, g)) for t0 in (0.7, 1.0, 1.3) for g in (0.9, 0.95, 1.0, 1.05, 1.1, 1.2)],
  "entropy":  lambda: [(f"a={a},b={b}", (lambda a, b: lambda i, lq, fr: a + b * ent(lq))(a, b)) for a in (0.5, 0.8, 1.0, 1.3) for b in (-0.5, 0.0, 0.5, 1.0, 2.0)],
  "margin":   lambda: [(f"a={a},b={b}", (lambda a, b: lambda i, lq, fr: max(0.3, a + b * margin(lq)))(a, b)) for a in (0.7, 1.0, 1.5, 2.0) for b in (-0.2, -0.1, 0.0, 0.1, 0.2)],
}
def score(rows, fn, maxpos=7):
    s = [acc(r, fn) for r in rows if r[0] < maxpos]; return (float(np.mean(s)), float(np.std(s) / math.sqrt(len(s))), len(s)) if s else (float("nan"), 0, 0)
classes = {"code": "code", "json": "json", "math": "math", "prose": "prose"}
res = {}
for cl in classes:
    srows = [r for t in SEARCH if t.startswith(cl) and os.path.exists(f"{D}/{t}.q") for r in load(t)]; erows = [r for t in EVAL if t.startswith(cl) and os.path.exists(f"{D}/{t}.q") for r in load(t)]
    if not srows or not erows: continue
    res[cl] = {"n_search": len(srows), "n_eval": len(erows)}
    for fam, mk in FAMILIES.items():
        best = max(((n, fn, score(srows, fn)[0]) for n, fn in mk()), key=lambda x: x[2]); ev = score(erows, best[1])
        res[cl][fam] = {"best_on_search": best[0], "search_acc": best[2], "eval_acc": ev[0], "eval_se": ev[1], "eval_rows": ev[2]}
    res[cl]["tau1_eval"] = dict(zip(("acc", "se", "rows"), score(erows, lambda i, lq, fr: 1.0)))
    # greedy-delta acceptance of the same rows: p(token with the highest q) = acceptance of the deterministic draft
    res[cl]["delta_eval"] = float(np.mean([r[5][int(np.argmax(r[4]))] for r in erows if r[0] < 7]))
    # per-position acceptance (tau=1) on eval
    pos = {}
    for r in erows: pos.setdefault(r[0], []).append(acc(r, lambda i, lq, fr: 1.0))
    res[cl]["by_position_tau1"] = {int(k): float(np.mean(v)) for k, v in sorted(pos.items())}
    posd = {}
    for r in erows: posd.setdefault(r[0], []).append(float(r[5][int(np.argmax(r[4]))]))
    res[cl]["by_position_delta"] = {int(k): float(np.mean(v)) for k, v in sorted(posd.items())}
    print(cl, json.dumps({k: v for k, v in res[cl].items() if not k.startswith("by_")}, indent=None)[:1500], flush=True)
json.dump(res, open(OUT, "w"), indent=1)
# --- fixed-tau curve and the coverage ceiling (acceptance of an oracle q = p restricted to the candidates = target mass the 16 candidates cover) on EVAL
curve = {}
for cl in classes:
    erows = [r for t in EVAL if t.startswith(cl) and os.path.exists(f"{D}/{t}.q") for r in load(t) if r[0] < 7]
    if not erows: continue
    curve[cl] = {"tau_curve": {str(t): float(np.mean([acc(r, lambda i, lq, fr, t=t: t) for r in erows])) for t in (0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0, 3.0)},
                 "coverage_ceiling": float(np.mean([1.0 - 0.0 for r in erows])) if False else None}
for cl in curve:
    rows = []
    for t in EVAL:
        if t.startswith(cl) and os.path.exists(f"{D}/{t}.q"):
            for l in open(f"{D}/{t}.q"):
                a, b = l.split("|")
                if int(a.split()[0]) < 7: rows.append(1.0 - float(b))
    curve[cl]["coverage_ceiling"] = float(np.mean(rows))
res["_curves"] = curve; json.dump(res, open(OUT, "w"), indent=1)
for cl, c in curve.items(): print(cl, {k: round(v, 3) for k, v in c["tau_curve"].items()}, "coverage ceiling", round(c["coverage_ceiling"], 3), "delta", round(res[cl]["delta_eval"], 3))
