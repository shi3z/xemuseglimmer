#!/usr/bin/env python3
"""Graphs for the B-Line port work. usage: bline_plots.py <data dir> <img dir>   (run with the venv python -I)"""
import json, os, sys, collections
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D, I = sys.argv[1:3]; os.makedirs(I, exist_ok=True)
def save(fig, n): fig.tight_layout(); [fig.savefig(f"{I}/{n}.{e}", dpi=140) for e in ("png", "svg")]; plt.close(fig)
R = collections.defaultdict(dict)
for l in open(f"{D}/p1_gemm_N_sweep.jsonl"):
    r = json.loads(l); t = r.get("total_ms", r.get("ms")); R[(r["K"], r["M"])].setdefault(r["path"], {})[r["N"]] = t
fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
for a, (K, M), nm in zip(ax, [(6656, 19968), (19968, 6656)], ["gate/up: 6656 -> 19968", "down: 19968 -> 6656"]):
    P = R[(K, M)]; Ns = sorted(P["engine_default"])
    best_a8 = {n: min(P[p][n] for p in P if p.startswith("w4a8") and n in P[p]) for n in Ns if any(n in P[p] for p in P if p.startswith("w4a8"))}
    eng = {n: P["engine_default"][n] for n in Ns}
    a.plot(Ns, [eng[n] / eng[n] for n in Ns], "k--", label="engine default (Q4_K, = 1.0)")
    a.plot(list(best_a8), [eng[n] / best_a8[n] for n in best_a8], "o-", color="#1f77b4", label="W4A8 one-plane g256 DPAS (incl. activation quantisation, best tile)")
    a.set_xscale("log", base=2); a.set_xlabel("N (activation rows)"); a.set_ylabel("speed-up over engine default"); a.set_title(nm); a.axhline(1, color="gray", lw=.5); a.legend(fontsize=8)
fig.suptitle("QAT g256 W4A8 GEMM on the unchanged Q4_K weights vs the current engine paths (Arc Pro B60, synthetic g256 weights, real shapes)", fontsize=9)
save(fig, "qat_repack_gemm_performance")
