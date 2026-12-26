#!/usr/bin/env python3
"""Multi-agent intelligence figures + table. usage: mi_plots.py <suite name> <out dir> file1.jsonl [file2.jsonl ...]"""
import json, sys, math, collections
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
name, O = sys.argv[1:3]; R = [json.loads(l) for f in sys.argv[3:] for l in open(f)]
G = collections.defaultdict(list)
for r in R: G[(r["config"], r["breadth"])].append(r)
def wilson(k, n, z=1.96):
    if n == 0: return 0, 0
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)); return (c - h) / d, (c + h) / d
rows = []
for (cfg, b), rs in sorted(G.items(), key=lambda kv: (kv[0][0] != "single", kv[0][0], kv[0][1])):
    k = sum(r["correct"] for r in rs); n = len(rs); lo, hi = wilson(k, n)
    cats = {c: (sum(r["correct"] for r in rs if r["cat"] == c), sum(1 for r in rs if r["cat"] == c)) for c in sorted({r["cat"] for r in rs})}
    rows.append(dict(config=cfg, breadth=b, n=n, correct=k, acc=k / n, lo=lo, hi=hi, tokens=np.mean([r["tokens"] for r in rs]), wall=np.mean([r["wall_s"] for r in rs]), calls=np.mean([r["calls"] for r in rs]), cats=cats))
    print("%-12s k=%d n=%d acc %.3f [%.2f,%.2f] tokens/task %6.0f wall/task %5.1fs calls %.1f | %s" % (cfg, b, n, k / n, lo, hi, rows[-1]["tokens"], rows[-1]["wall"], rows[-1]["calls"], " ".join(f"{c}:{a}/{m}" for c, (a, m) in cats.items())))
json.dump(rows, open(f"{O}/../../data/xe2_multi_agent/intel_{name}.json", "w"), indent=1)
col = {"single": "k", "flat": "tab:blue", "hier": "tab:orange", "hypver": "tab:green", "debate": "tab:red", "specialists": "tab:purple"}
for xkey, xl, fn in (("tokens", "generated tokens per task (mean)", "agent_intelligence_vs_token_budget"), ("wall", "wall-clock seconds per task (mean, 8-way batched decode on one B60)", "agent_intelligence_vs_wallclock_budget")):
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for cfg in col:
        pts = [r for r in rows if r["config"] == cfg]
        if not pts: continue
        ax.errorbar([p[xkey] for p in pts], [100 * p["acc"] for p in pts], yerr=[[100 * (p["acc"] - p["lo"]) for p in pts], [100 * (p["hi"] - p["acc"]) for p in pts]], fmt="o-" if len(pts) > 1 else "o", color=col[cfg], label=cfg, capsize=3)
        for p in pts: ax.annotate(f"k={p['breadth']}", (p[xkey], 100 * p["acc"]), textcoords="offset points", xytext=(4, 4), fontsize=7)
    ax.set_xlabel(xl); ax.set_ylabel("task accuracy, % (bars: 95% Wilson interval)"); ax.set_xscale("log"); ax.set_title(f"Agent intelligence vs {'token' if xkey == 'tokens' else 'wall-clock'} budget ({name}; {rows[0]['n']} tasks per point, one run, 5 task types)", fontsize=9); ax.legend(fontsize=8); ax.set_ylim(0, 105)
    fig.tight_layout(); [fig.savefig(f"{O}/{fn}_{name}.{e}", dpi=140) for e in ("png", "svg")]; plt.close(fig)
