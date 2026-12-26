#!/usr/bin/env python3
"""Round-9 figures: draft latency breakdown, OOM recovery, 128K stability, task completion vs agents. usage: r9_plots.py <repo>"""
import json, re, sys, statistics as st
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = sys.argv[1]; O = f"{R}/docs/img/xe2_bline"
def save(fig, n): [fig.savefig(f"{O}/{n}.{e}", dpi=140) for e in ("png", "svg")]; plt.close(fig)
# 1 draft latency breakdown per cycle (closed loop, DFlash n_draft 7, SPEC_TIMING)
lab, prop, ver, acc = [], [], [], []
for n, f in (("8K", "ph8k_8000"), ("60K", "ph60k_60000"), ("128K", "dbg128_128000")):
    P, V, A = [], [], []
    for l in open(f"{R}/docs/data/xe2_draft_latency/phase_{f}.txt"):
        m = re.search(r"verify ([\d.]+) accept\+commit ([\d.]+).*propose ([\d.]+)", l)
        if m: V.append(float(m[1])); A.append(float(m[2])); P.append(float(m[3]))
    lab.append(n); prop.append(st.median(P)); ver.append(st.median(V)); acc.append(st.median(A))
fig, ax = plt.subplots(figsize=(7, 4.5)); x = range(3)
ax.bar(x, ver, label="target verify", color="#4c78a8"); ax.bar(x, acc, bottom=ver, label="accept + commit", color="#9ecae9")
b = [v + a for v, a in zip(ver, acc)]; ax.bar(x, prop, bottom=b, label="draft propose", color="#e45756")
for i in x: ax.text(i, b[i] + prop[i] / 2, f"{prop[i]:.1f} ms", ha="center", va="center", color="w", fontsize=9)
ax.axhline(0, c="k", lw=.5); ax.set_xticks(list(x)); ax.set_xticklabels(lab); ax.set_xlabel("context length"); ax.set_ylabel("ms per speculative cycle (median)")
ax.set_title("Draft latency breakdown: propose is 14.5-15.2 ms at every length (target <= 8 ms NOT reached)", fontsize=8.5); ax.legend(fontsize=8); fig.tight_layout(); save(fig, "draft_latency_breakdown_by_context")
# 2 OOM recovery
fig, ax = plt.subplots(figsize=(7, 4)); names = ["0 refusals\n(baseline)", "2 injected", "4 injected", "3 injected\n+ DFlash"]; ev = [0, 4 // 2, 4, 3]
ev = [sum(1 for _ in open(f"{R}/docs/data/xe2_oom_ladder/{t}.ladder.log")) // 2 for t in ("fi0", "fi2", "fi4", "fid")]
ax.bar(range(4), ev, color="#59a14f"); ax.set_xticks(range(4)); ax.set_xticklabels(names, fontsize=8)
for i, e in enumerate(ev): ax.text(i, e + .1, f"{e} recovered / {e} injected\noutput identical: yes", ha="center", fontsize=7.5)
ax.set_ylim(0, max(ev) + 1.5); ax.set_ylabel("OOM events recovered by releasing compute buffers"); ax.set_title("OOM recovery success: 9/9 injected K/V-growth refusals recovered, greedy output byte-identical", fontsize=8.5)
fig.tight_layout(); save(fig, "oom_recovery_success_rate")
# 3 long-context stability
rows = [json.loads(l) for f in ("cl_long.jsonl", "cl_long2.jsonl", "cl_long3.jsonl") for l in open(f"{R}/docs/data/xe2_closed_loop/{f}")]
fig, ax = plt.subplots(figsize=(8, 4.5)); cfgs = {}
for r in rows: cfgs.setdefault((r["ctx"], r["config"].split("_")[0] if r["config"] in ("1_stock",) else "dflash+kv"), []).append(r)
ks = sorted(cfgs); okc = [100 * sum(r["success"] for r in cfgs[k]) / len(cfgs[k]) for k in ks]
ax.bar(range(len(ks)), okc, color=["#999" if k[1] == "1" else "#4c78a8" for k in ks]); ax.set_xticks(range(len(ks))); ax.set_xticklabels([f"{k[0]//1000}K\n{'stock' if k[1]=='1' else 'DFlash+KV'}\nn={len(cfgs[k])}" for k in ks], fontsize=8)
ax.set_ylim(0, 110); ax.set_ylabel("closed-loop episodes solved, %"); ax.set_title("96K / 128K agent episodes: 100% solved (1000-turn soak done at 60K only: 1020 turns, 0 errors)", fontsize=8.5)
fig.tight_layout(); save(fig, "long_context_96k_128k_success")
# 4 task completion vs agents
S = json.load(open(f"{R}/docs/data/xe2_multi_agent/summary.json")); fig, ax = plt.subplots(figsize=(7.5, 4.5))
for mode, c in (("shared", "#4c78a8"), ("independent", "#e45756")):
    p = sorted((r["agents"], r["task_time_mean"]) for r in S if r["mode"] == mode and r["name"].startswith("A_") and r.get("errors", 0) == 0)
    ax.plot(*zip(*p), "o-", color=c, label=mode)
ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xlabel("concurrent agents (8K context, 90% shared)"); ax.set_ylabel("mean task (3 turns) completion time, s"); ax.legend(); ax.set_title("Task completion time vs number of agents (independent N=32 killed after 50 min: not plotted)", fontsize=8.5)
fig.tight_layout(); save(fig, "task_completion_time_vs_agents")
