#!/usr/bin/env python3
"""Hard multi-agent suite analysis. usage: mh_plots.py <img dir> <data dir> <tune1.jsonl,tune2,...> <final.jsonl> [tag]"""
import json, sys, math, collections, random
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
IMG, DATA, TUNE, FINAL = sys.argv[1:5]; TAG = sys.argv[5] if len(sys.argv) > 5 else "hard"
tune = [json.loads(l) for f in TUNE.split(",") for l in open(f)]; fin = [json.loads(l) for l in open(FINAL)]
def wilson(k, n, z=1.96):
    if n == 0: return 0, 0
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)); return (c - h) / d, (c + h) / d
def binom2(b, c):  # exact two-sided McNemar
    n = b + c
    if n == 0: return 1.0
    k = min(b, c); p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n * 2; return min(1.0, p)
COST = lambda r: r["ptokens"] * 0.1 + r["tokens"]   # estimated GPU work: a prefilled token costs ~1/10 of a decoded token (560 tok/s prefill vs ~45 tok/s decode, ~12x); estimate, not a measurement
by = collections.defaultdict(dict)
for r in fin: by[r["method"]][(r["cat"], r["d"], r["i"], r["seed"])] = r
order = ["single", "extended", "repeat", "parallel", "bestofn", "genver", "debate", "hier", "hier_nover", "specialists", "tree"]; ms = [m for m in order if m in by]
common = set.intersection(*[set(by[m]) for m in ms]) if ms else set(); print("methods", ms, "problems common to all", len(common))
lines = ["| method | acc (95% Wilson) | vs single (paired: wins/losses, exact McNemar p) | tokens/prob | wall s/prob | est. GPU cost/prob | recovery (first wrong -> final right) |", "|---|---|---|---|---|---|---|"]; S = {}
for m in ms:
    rs = [by[m][k] for k in sorted(common)]; k_ = sum(r["correct"] for r in rs); n = len(rs); lo, hi = wilson(k_, n)
    if m != "single" and "single" in by:
        b = sum(1 for k in common if by[m][k]["correct"] and not by["single"][k]["correct"]); c = sum(1 for k in common if not by[m][k]["correct"] and by["single"][k]["correct"]); cmp_ = f"{b}/{c}, p={binom2(b, c):.2f}"
    else: cmp_ = "-"
    fw = [r for r in rs if not r["first_correct"]]; rec = (f"{sum(r['correct'] for r in fw)}/{len(fw)}" if fw else "-")
    S[m] = dict(acc=k_ / n, lo=lo, hi=hi, tokens=np.mean([r["tokens"] for r in rs]), wall=np.mean([r["wall_s"] for r in rs]), cost=np.mean([COST(r) for r in rs]), n=n)
    lines.append(f"| {m} | {100 * k_ / n:.0f}% [{100 * lo:.0f},{100 * hi:.0f}] ({k_}/{n}) | {cmp_} | {S[m]['tokens']:.0f} | {S[m]['wall']:.0f} | {S[m]['cost']:.0f} | {rec} |")
open(f"{DATA}/hard_{TAG}_table.md", "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
col = {m: c for m, c in zip(order, ["k", "tab:gray", "tab:brown", "tab:blue", "tab:cyan", "tab:green", "tab:red", "tab:orange", "gold", "tab:purple", "tab:pink"])}
for key, xl, fn in (("tokens", "generated tokens per problem (mean)", "agent_intelligence_vs_token_budget"), ("wall", "wall-clock seconds per problem (mean, sequential problems)", "agent_intelligence_vs_wallclock_budget"), ("cost", "estimated GPU work per problem (prompt tokens x0.1 + generated tokens)", "agent_intelligence_vs_gpu_compute_budget")):
    fig, ax = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw=dict(width_ratios=[1, 1]))
    for m in ms: ax[0].errorbar(S[m][key], 100 * S[m]["acc"], yerr=[[100 * (S[m]["acc"] - S[m]["lo"])], [100 * (S[m]["hi"] - S[m]["acc"])]], fmt="o", color=col[m], capsize=3, label=m)
    ax[0].set_xscale("log"); ax[0].set_xlabel(xl); ax[0].set_ylabel("accuracy, % (95% Wilson)"); ax[0].set_ylim(0, 100); ax[0].legend(fontsize=7, ncol=2); ax[0].set_title("natural cost of each method", fontsize=9)
    keyf = {"tokens": lambda r: r["tokens"], "wall": lambda r: r["wall_s"], "cost": COST}[key]; allc = [keyf(by[m][k]) for m in ms for k in common]; grid = np.geomspace(max(1, min(allc)), max(allc), 40)
    for m in ms: ax[1].plot(grid, [100 * np.mean([by[m][k]["correct"] and keyf(by[m][k]) <= B for k in common]) for B in grid], color=col[m], label=m)
    ax[1].set_xscale("log"); ax[1].set_xlabel("per-problem budget cap (a problem counts only if finished within the cap)"); ax[1].set_ylabel("accuracy under cap, %"); ax[1].set_ylim(0, 100); ax[1].set_title("accuracy at equal budget cap", fontsize=9)
    fig.suptitle(f"Agent intelligence vs {key} budget: {len(common)} problem-seed pairs ({len({k[3] for k in common})} seed(s) x 24 problems), official sampling (pilot: wide intervals)", fontsize=9); fig.tight_layout(); [fig.savefig(f"{IMG}/{fn}_{TAG}.{e}", dpi=140) for e in ("png", "svg")]; plt.close(fig)
# accuracy vs difficulty: tune split single agent (all levels) and final split by method
fig, ax = plt.subplots(1, 2, figsize=(13, 4.8)); cats = sorted({r["cat"] for r in tune})
for c in cats:
    xs = sorted({r["d"] for r in tune if r["cat"] == c}); ax[0].plot(xs, [100 * np.mean([r["correct"] for r in tune if r["cat"] == c and r["d"] == d]) for d in xs], "o-", label=c)
ax[0].set_xlabel("difficulty level d (generator parameter)"); ax[0].set_ylabel("single-agent accuracy, % (tune split, 3-4 problems per point)"); ax[0].legend(fontsize=7); ax[0].set_title("calibration: some categories saturate", fontsize=9); ax[0].set_ylim(-3, 103)
hard = [m for m in ("single", "parallel", "hier", "tree") if m in by]
for m in hard:
    ds = sorted({k[1] for k in common}); ax[1].plot(ds, [100 * np.mean([by[m][k]["correct"] for k in common if k[1] == d]) for d in ds], "o-", label=m, color=col[m])
ax[1].set_xlabel("difficulty level d"); ax[1].set_ylabel("accuracy, % (final split, pooled over categories)"); ax[1].legend(fontsize=7); ax[1].set_ylim(-3, 103); ax[1].set_title("final split by difficulty level", fontsize=9)
fig.tight_layout(); [fig.savefig(f"{IMG}/accuracy_vs_task_difficulty_{TAG}.{e}", dpi=140) for e in ("png", "svg")]
