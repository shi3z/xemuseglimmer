#!/usr/bin/env python3
"""Graphs for the agent-hybrid experiment (English PNG + SVG). usage: hybrid_plots.py <data dir> <img dir>"""
import json, re, sys, collections
import matplotlib, matplotlib.ticker; matplotlib.use("Agg"); import matplotlib.pyplot as plt, numpy as np
D, O = sys.argv[1:3]
def save(fig, n): fig.savefig(f"{O}/{n}.png", dpi=150, bbox_inches="tight"); fig.savefig(f"{O}/{n}.svg", bbox_inches="tight"); plt.close(fig)
# 1. attention dispatch heatmap: oneMKL pipeline time / single-launch TILE-VEC time (>1 = TILE/VEC faster)
R = collections.defaultdict(dict)
for l in open(f"{D}/phase2_attn_microbench.jsonl"):
    d = json.loads(l); R[(d["nkv"], d["nq"])][d["variant"]] = d["ms"]
NQ = [1, 2, 4, 7, 8, 12, 16, 24, 32, 64]; KV = [512, 2048, 8192, 16384, 32768, 61440]
M = np.array([[R[(k, q)]["mkl"] / R[(k, q)]["nomkl"] for q in NQ] for k in KV])
fig, ax = plt.subplots(figsize=(8.5, 4.2)); im = ax.imshow(np.log2(M), cmap="RdBu_r", vmin=-3, vmax=3, aspect="auto")
ax.set_xticks(range(len(NQ)), NQ); ax.set_yticks(range(len(KV)), ["512", "2K", "8K", "16K", "32K", "60K"])
for i in range(len(KV)):
    for j in range(len(NQ)): ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center", fontsize=7)
ax.set_xlabel("query rows"); ax.set_ylabel("KV length"); ax.set_title("Attention path map (GQA 16, head dim 128, f16 KV): oneMKL pipeline time / TILE-VEC time\n>1 (red): TILE/VEC faster; <1 (blue): MKL faster. KV 512 is below the MKL minimum (1024) so both use TILE/VEC", fontsize=8)
fig.colorbar(im, label="log2(MKL / TILE-VEC)"); save(fig, "attn_dispatch_heatmap")
# 2. incremental prefill latency (prefix cache hit, appended tokens), base vs MIN_Q=8
def load(tag):
    X = collections.defaultdict(dict)
    for l in open(f"{D}/phase2_inc_{tag}.txt"):
        m = re.match(r"(\S+) (\S+) \[list (\d+)\] prompt_tokens=(\d+) prefill_ms=([\d.]+)", l)
        if m and int(m[4]) > 0: X[m[2]][int(m[3])] = (int(m[4]), float(m[5]))
    return X
B, Q, T = load("base"), load("minq8"), load("tile1500")
fig, axs = plt.subplots(1, 4, figsize=(15, 3.6), sharey=False)
for ax, k in zip(axs, ("8k", "16k", "32k", "60k")):
    base0 = min(v[0] for v in B[k].values()) - 0
    for X, n, st in ((B, "stock (MIN_Q=32)", "o-"), (Q, "MIN_Q=8", "s-"), (T, "TILE/VEC attention forced", "^:")):
        xs = sorted(i for i in X[k]); ax.plot([X[k][i][0] - (B[k][1][0] - 23) for i in xs], [X[k][i][1] for i in xs], st, label=n, ms=4)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter()); ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter()); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.set_xticks([23, 64, 128, 300, 600, 1200]); ax.set_title(f"context {k}"); ax.set_xlabel("appended tokens"); ax.grid(alpha=.3)
axs[0].set_ylabel("prefill latency (ms)"); axs[0].legend(fontsize=7); fig.suptitle("Incremental prefill latency after a prefix-cache hit (greedy, 1 new token)"); save(fig, "incremental_prefill_latency")
# 3. long-context decode performance
ctx = ["8k", "16k", "30k"]; plain = {"8k": 22.3, "16k": 20.07, "30k": 17.39, "60k": 13.53}
dy = collections.defaultdict(dict)
for l in open(f"{D}/phase2_dynamic_vs_static_real_model.txt"):
    m = re.match(r"(\S+) (\S+) .*decode_tok_s=([\d.]+)", l)
    if m: dy[m[2]].setdefault(m[1], []).append(float(m[3]))
fig, ax = plt.subplots(figsize=(7, 4)); w = .25; x = np.arange(len(ctx))
ax.bar(x - w, [plain[c] for c in ctx], w, label="plain (1-row decode)"); ax.bar(x, [np.mean(dy["base"][c]) for c in ctx], w, label="DFlash, stock MIN_Q=32")
ax.bar(x + w, [np.mean(dy["minq8"][c]) for c in ctx], w, label="DFlash, MIN_Q=8"); ax.set_xticks(x, ["8K", "16K", "30K"]); ax.set_ylabel("decode tok/s (greedy)")
ax.set_xlabel("context length (DFlash does not fit 24 GB beyond ~30K)"); ax.set_title("Long-context decode, Arc Pro B60"); ax.legend(fontsize=8)
for i, c in enumerate(ctx): ax.text(i + w, np.mean(dy["minq8"][c]) + .4, f"x{np.mean(dy['minq8'][c])/np.mean(dy['base'][c]):.2f}", ha="center", fontsize=8)
save(fig, "long_context_decode")
print("ok")
# ---- Phase 3: draft length vs context
def nd_table(name):
    R = collections.defaultdict(list)
    for l in open(f"{D}/phase3_4_{name}.txt"):
        p = l.split()
        if len(p) >= 7: R[(p[0], int(p[1]))].append(float(p[2]))
    return {k: np.mean(v) for k, v in R.items()}
S0, S8 = nd_table("nd_stock"), nd_table("nd_minq8")
fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, T, title in ((axs[0], S0, "stock attention threshold (MIN_Q=32)"), (axs[1], S8, "MIN_Q=8")):
    for k, c in (("8k", "C0"), ("16k", "C1"), ("30k", "C2")):
        xs = [3, 5, 7, 9, 11, 15]; ax.plot(xs, [T[(k, n)] for n in xs], "o-", color=c, label=f"{k} context")
    ax.set_title(title); ax.set_xlabel("n_draft (verify rows = n_draft + 1)"); ax.grid(alpha=.3)
axs[0].set_ylabel("DFlash greedy decode tok/s"); axs[0].legend()
fig.suptitle("Draft length vs. context length (prose prompts; 8-row verifies take the TILE path, 16-row the MKL path when MIN_Q<=16)", fontsize=9); save(fig, "draft_length_vs_context")
# ---- Phase 4: acceptance by draft position, greedy vs official sampling
txt = open(f"{D}/phase3_4_sd.txt").read(); acc_pos = {}
cls = lambda t: "code" if t.startswith("code") else "json" if t.startswith("json") else "math" if t.startswith("math") else "prose (short)" if t.startswith("prose") else "prose (8K-16K ctx)"
agg = collections.defaultdict(lambda: [collections.Counter(), collections.Counter()]); dg = collections.defaultdict(list)
for b in re.split(r"### ", txt)[1:]:
    tag, mode, nd = b.split("\n")[0].split(); h = re.search(r"spec accept hist \(n:k=count\): (.*)", b)
    if not h: continue
    for it in h[1].split():
        nk, c = it.split("="); n, k = map(int, nk.split(":")); c = int(c)
        for j in range(1, n + 1):
            if j <= k + 1: agg[(cls(tag), mode)][0][j] += c
            if j <= k: agg[(cls(tag), mode)][1][j] += c
    sd = re.search(r"mean p_trunc\(draft\) ([\d.]+).*?mean top1 p_trunc ([\d.]+)\s+draft==argmax ([\d.]+)", b)
    if sd: dg[cls(tag)].append(tuple(map(float, sd.groups())))
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
for i, c in enumerate(("code", "json", "math", "prose (short)", "prose (8K-16K ctx)")):
    for mode, ls in (("greedy", "--"), ("sampled", "-")):
        t, a = agg[(c, mode)]; xs = [j for j in range(1, 11) if t[j] >= 5]
        axs[0].plot(xs, [a[j] / t[j] for j in xs], ls, color=f"C{i}", marker="o", ms=3, label=f"{c}, {mode}" if mode == "sampled" else None)
axs[0].set_xlabel("draft position"); axs[0].set_ylabel("conditional acceptance (given earlier positions accepted)"); axs[0].set_ylim(0, 1.05)
axs[0].set_title("Acceptance by draft position (solid: T=1, top-p 0.95, top-k 64; dashed: greedy)", fontsize=8); axs[0].legend(fontsize=7); axs[0].grid(alpha=.3)
names = ["code", "json", "math", "prose (short)", "prose (8K-16K ctx)"]; x = np.arange(len(names))
pd_ = [np.mean([v[0] for v in dg[n]]) for n in names]; t1 = [np.mean([v[1] for v in dg[n]]) for n in names]
axs[1].bar(x - .18, pd_, .36, label="p_target(draft token)  = acceptance probability"); axs[1].bar(x + .18, t1, .36, label="p_target(top-1 token)  = best any deterministic draft could do")
axs[1].set_xticks(x, [n.replace(" (", "\n(") for n in names], fontsize=7); axs[1].set_ylim(0, 1.05); axs[1].legend(fontsize=7); axs[1].set_title("Official sampling: draft token vs target mode (mean over tested positions)", fontsize=8)
save(fig, "sampling_acceptance_by_position")
# ---- Phase 5: agent end-to-end latency
STARTUP = 19.6; cfgs = [("nocache_stock_nd15", "no prefix cache\nstock, n_draft 15"), ("cache_stock_nd15", "prefix cache\nstock, n_draft 15"), ("cache_tuned_nd7", "prefix cache\nMIN_Q=12, n_draft 7"), ("cache_tuned_adaptive", "prefix cache\nMIN_Q=12, adaptive")]
fig, axs = plt.subplots(1, 2, figsize=(12, 4)); pre = []; dec = []; ttft = {}
for t, n in cfgs:
    L = open(f"{D}/phase5_agent_{t}.txt").read(); pf = [float(m[2]) / 1000 for m in re.finditer(r"prompt_tokens=(\d+) prefill_ms=([\d.]+)", L)]; w = float(re.search(r"wall ([\d.]+)", L)[1])
    pre.append(sum(pf)); dec.append(w - STARTUP - sum(pf)); ttft[t] = pf
x = np.arange(len(cfgs)); axs[0].bar(x, pre, label="prefill (sum of TTFT)"); axs[0].bar(x, dec, bottom=pre, label="decode + sampling (wall - startup - prefill)")
for i in range(len(cfgs)): axs[0].text(i, pre[i] + dec[i] + 2, f"{pre[i]+dec[i]:.0f} s", ha="center")
axs[0].set_xticks(x, [n for _, n in cfgs], fontsize=7); axs[0].set_ylabel("seconds for a 10-turn agent session"); axs[0].legend(fontsize=8); axs[0].set_title("Synthetic agent session (tool results, growing prefix), T=1 top-p .95 top-k 64, DFlash", fontsize=8)
for t, n in cfgs: axs[1].plot(range(1, 11), ttft[t], "o-", ms=3, label=n.replace("\n", ", "))
axs[1].set_yscale("log"); axs[1].set_xlabel("turn"); axs[1].set_ylabel("TTFT (s)"); axs[1].legend(fontsize=6); axs[1].grid(alpha=.3); axs[1].set_title("Time to first token per turn", fontsize=8)
save(fig, "agent_end_to_end_latency"); print("ok2")
