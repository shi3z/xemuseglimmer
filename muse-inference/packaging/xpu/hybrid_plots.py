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
