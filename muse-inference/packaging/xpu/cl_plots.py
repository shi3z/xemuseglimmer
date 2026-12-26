#!/usr/bin/env python3
"""Closed-loop figures. usage: cl_plots.py cl.jsonl outdir"""
import json, sys, collections
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = [json.loads(l) for l in open(sys.argv[1])]; O = sys.argv[2]
names = {"1_stock": "plain decode", "2_dflash": "DFlash (prob.), flat KV", "3_dflash_kv": "+ layer-aware KV", "4_dflash_kv_w4a8": "+ W4A8 prefill", "5_dflash_kv_w4a8_copy": "+ copy lookup"}
cfgs = list(names); tasks = ["bugfix", "json_edit", "refactor", "doc_qa", "tool_out"]
def save(fig, n): fig.tight_layout(); [fig.savefig(f"{O}/{n}.{e}", dpi=140) for e in ("png", "svg")]; plt.close(fig)
fig, axs = plt.subplots(1, 2, figsize=(14, 4.8), sharey=False)
for ax, ctx in zip(axs, (8000, 60000)):
    w = 0.16
    for i, c in enumerate(cfgs):
        m = []; s = []
        for t in tasks:
            v = [r["wall_s"] for r in R if r["ctx"] == ctx and r["config"] == c and r["task"] == t]; m.append(np.median(v)); s.append((min(v), max(v)))
        ax.bar(np.arange(5) + (i - 2) * w, m, w, label=names[c], yerr=[[a - b[0] for a, b in zip(m, s)], [b[1] - a for a, b in zip(m, s)]], capsize=2)
    ax.set_xticks(range(5)); ax.set_xticklabels(tasks); ax.set_ylabel("task completion time, s (median of 3 seeds, bars = min..max)"); ax.set_title(f"Closed-loop agent tasks, {ctx // 1000}K-token context (temp 1.0, top-p 0.95, top-k 64)", fontsize=9)
    ax.legend(fontsize=7)
save(fig, "agent_task_completion_time")
fig, ax = plt.subplots(figsize=(9, 4.2))
for j, ctx in enumerate((8000, 60000)):
    for i, c in enumerate(cfgs):
        rs = [r for r in R if r["ctx"] == ctx and r["config"] == c]; ok = sum(r["success"] for r in rs); vc = sum(t["valid_call"] for r in rs for t in r["turn_log"]) / sum(len(r["turn_log"]) for r in rs)
        ax.bar(j * 6 + i, 100 * ok / len(rs), color=f"C{i}", label=names[c] if j == 0 else None); ax.text(j * 6 + i, 100 * ok / len(rs) + 1, f"{ok}/{len(rs)}\nvalid {100 * vc:.0f}%", ha="center", fontsize=7)
ax.set_xticks([2, 8]); ax.set_xticklabels(["8K context", "60K context"]); ax.set_ylim(0, 125); ax.set_ylabel("task success rate, % (checked on sandbox files)"); ax.set_title("Agent task success rate (15 episodes per bar: 5 tasks x 3 seeds; valid = valid tool-call turns)", fontsize=9); ax.legend(fontsize=7, loc="lower right")
save(fig, "agent_task_success_rate")
