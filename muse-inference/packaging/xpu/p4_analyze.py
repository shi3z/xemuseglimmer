#!/usr/bin/env python3
"""Copy-lookup analysis: per task and arm, aggregate decode tok/s per seed (sum tokens / sum decode time), mean +- sd over seeds, paired speed-up vs the copy-off arm.
usage: p4_analyze.py <copyb2.jsonl> <stats file> <out png base>"""
import json, sys, collections, re, statistics as st
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
src, stats, outb = sys.argv[1:4]
A = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0.0]))   # (arm,kind) -> seed -> [tokens, ms]
for l in open(src):
    r = json.loads(l); a = A[(r["arm"], r["kind"])][r["seed"]]; a[0] += r["completion_tokens"]; a[1] += r["decode_ms"]
arms = [a for a in ["rs", "copy", "copy_skip", "copy_c12", "copy_c24_skip"] if any(k[0] == a for k in A)]; kinds = ["code_partial", "rewrite_all", "refactor", "json_edit", "tool_reuse", "prose"]
def tps(arm, kind): return {s: v[0] / v[1] * 1000 for s, v in A[(arm, kind)].items() if v[1] > 0}
res = {}
for k in kinds:
    base = tps("rs", k)
    for a in arms:
        t = tps(a, k); seeds = sorted(set(t) & set(base)); sp = [t[s] / base[s] for s in seeds]
        res[(a, k)] = dict(tok_s=float(np.mean(list(t.values()))) if t else 0, sd=float(np.std(list(t.values()))) if t else 0, speedup=float(np.mean(sp)) if sp else 1, sp_sd=float(np.std(sp)) if sp else 0, n=len(seeds))
        print(f"{k:13s} {a:10s} tok/s {res[(a,k)]['tok_s']:6.1f} +-{res[(a,k)]['sd']:4.1f}  paired speed-up vs rs {res[(a,k)]['speedup']:.3f} +-{res[(a,k)]['sp_sd']:.3f} (n={len(seeds)})")
acc = collections.defaultdict(list)
for l in open(stats):
    m = re.match(r"(\w+) seed(\d+) .*?totals proposed (\d+) accepted (\d+) verifies (\d+); copy proposed (\d+) accepted (\d+) verifies (\d+)", l)
    if m: acc[m[1]].append([int(x) for x in m.groups()[2:]])
for a, v in acc.items():
    v = np.array(v).sum(0); print(a, "all-proposal accept %.3f; copy proposals %d accepted %d (%.3f) in %d of %d verifies" % (v[1] / max(1, v[0]), v[3], v[4], v[4] / max(1, v[3]), v[5], v[2]))
fig, ax = plt.subplots(1, 2, figsize=(13, 4.4)); n = len(arms); w = 0.8 / n
lab = {"rs": "probabilistic DFlash (copy off)", "copy": "copy: ctx 4, span 8-16", "copy_skip": "copy: ctx 4, skip draft at >=12", "copy_c12": "copy: ctx 12, span 8-16", "copy_c24_skip": "copy: ctx 24, skip draft at >=12"}
for i, a in enumerate(arms):
    ax[0].bar(np.arange(len(kinds)) + (i - (n - 1) / 2) * w, [res[(a, k)]["tok_s"] for k in kinds], w, yerr=[res[(a, k)]["sd"] for k in kinds], label=lab.get(a, a))
    if a != "rs": ax[1].bar(np.arange(len(kinds)) + (i - (n - 1) / 2) * w, [res[(a, k)]["speedup"] for k in kinds], w, yerr=[res[(a, k)]["sp_sd"] for k in kinds], label=lab.get(a, a))
for x in ax: x.set_xticks(range(len(kinds))); x.set_xticklabels(kinds, rotation=20, fontsize=8)
ax[0].set_ylabel("decode tok/s (mean over seeds)"); ax[0].legend(fontsize=6); ax[0].set_title("Copy lookup: decode throughput by task (official sampling)")
ax[1].axhline(1, color="gray", lw=.7); ax[1].set_ylabel("paired speed-up vs copy off"); ax[1].set_title("Copy lookup speed-up (mean +- sd over 4 seeds)"); ax[1].legend(fontsize=6)
fig.tight_layout(); [fig.savefig(f"{outb}.{e}", dpi=140) for e in ("png", "svg")]
