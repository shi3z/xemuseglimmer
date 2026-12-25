#!/usr/bin/env python3
"""Graphs for the B-Line port work. usage: bline_plots.py <data dir> <img dir>   (run with the venv python -I)"""
import numpy as np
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

def inc_fig():
    import statistics as st
    f = f"{D.replace('xe2_bline', 'xe2_w4a8_e2e')}/incremental_prefill_8k.jsonl"
    if not os.path.exists(f): return
    R = collections.defaultdict(list)
    for l in open(f):
        r = json.loads(l); R[(r["arm"], r["n_req"])].append((r["prompt_tokens"] - 7623, r["prefill_ms"]))
    arms = [("off", "#7f7f7f", "stock Q4_K path"), ("w4a8_gu", "#1f77b4", "W4A8 gate/up (KL 0.0009: meets criterion)"), ("w4a8_gu_down", "#ff7f0e", "W4A8 gate/up+down"), ("w4a8_all", "#d62728", "W4A8 all linears (KL 0.0029)")]
    ns = sorted({k[1] for k in R}); fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    for a, c, lab in arms:
        xs = [st.median(x[0] for x in R[(a, n)]) for n in ns]; ys = [st.median(x[1] for x in R[(a, n)]) for n in ns]
        ax[0].plot(xs, ys, "o-", color=c, label=lab)
        if a != "off": ax[1].plot(xs, [st.median(x[1] for x in R[("off", n)]) / y for n, y in zip(ns, ys)], "o-", color=c, label=lab)
    ax[0].set_xscale("log", base=2); ax[0].set_yscale("log"); ax[0].set_xlabel("new tokens after an 8k cached prefix"); ax[0].set_ylabel("incremental prefill latency [ms] (median of 3)"); ax[0].legend(fontsize=7); ax[0].set_title("Incremental prefill, prefix cache hit (8k context)")
    ax[1].axhline(1, color="gray", lw=.6); ax[1].set_xscale("log", base=2); ax[1].set_xlabel("new tokens after an 8k cached prefix"); ax[1].set_ylabel("speed-up over stock"); ax[1].set_title("Speed-up of the opt-in W4A8 path"); ax[1].legend(fontsize=7)
    save(fig, "incremental_prefill_w4a8")
inc_fig()

def quality_fig():
    import glob
    D2 = D.replace("xe2_bline", "xe2_w4a8_e2e")
    rows = [("floor", "FP16 path, chunk 256 vs 512\n(noise floor)"), ("gu", "gate/up"), ("down", "down"), ("qkv", "Q/K/V/gate"), ("o", "o_proj"), ("gudown", "gate/up + down"), ("all", "all linears"), ("allg8", "all, act. groups of 32")]
    have = [(k, l) for k, l in rows if os.path.exists(f"{D2}/quality_{k}.json")]
    if not have: return
    J = {k: json.load(open(f"{D2}/quality_{k}.json")) for k, _ in have}
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4)); xs = range(len(have))
    ax[0].bar(xs, [J[k]["kl_mean"] for k, _ in have], color=["#7f7f7f"] + ["#1f77b4"] * (len(have) - 1)); ax[0].axhline(0.001, color="r", ls="--", lw=1); ax[0].text(len(have) - 0.5, 0.00105, "provisional limit 0.001", color="r", ha="right", fontsize=8)
    ax[0].set_xticks(list(xs)); ax[0].set_xticklabels([l for _, l in have], rotation=35, ha="right", fontsize=7); ax[0].set_ylabel("mean KL(stock || W4A8)"); ax[0].set_title("Quality of the opt-in W4A8 path by matrix group (20 prompts, teacher-forced)")
    ax[1].bar(xs, [100 * J[k]["top1"] for k, _ in have], color=["#7f7f7f"] + ["#1f77b4"] * (len(have) - 1)); ax[1].axhline(99, color="r", ls="--", lw=1); ax[1].set_ylim(97, 100.2)
    ax[1].set_xticks(list(xs)); ax[1].set_xticklabels([l for _, l in have], rotation=35, ha="right", fontsize=7); ax[1].set_ylabel("top-1 agreement [%]"); ax[1].set_title("Top-1 agreement with the stock path")
    save(fig, "w4a8_quality_by_group")
quality_fig()

def kv_figs():
    D3 = D.replace("xe2_bline", "xe2_layer_kv")
    def load(n):
        f = f"{D3}/{n}.jsonl"
        return [json.loads(l) for l in open(f)] if os.path.exists(f) else []
    flat = load("lc_kv_flat"); r8 = load("lc_kv_ring"); r4 = [r for r in load("lc_kv_ring4096") if r.get("tokens")]
    if not flat: return
    kt = {"8k": 8, "16k": 16, "32k": 32, "60k": 60, "128k": 128}
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    for rows, lab, c in [(flat, "flat layout (stock)", "#7f7f7f"), (r8, "layer-aware KV, 8192 window slots", "#1f77b4"), (r4, "layer-aware KV, 4096 window slots", "#d62728")]:
        if not rows: continue
        ax[0].plot([kt[r["ctx"]] for r in rows], [r["vram_peak_mib"] / 1024 for r in rows], "o-", color=c, label=lab)
        ax[1].plot([kt[r["ctx"]] for r in rows], [r["tok_s"] for r in rows], "o-", color=c, label=lab)
    ax[0].plot([128], [24.0], "x", color="#7f7f7f", ms=10); ax[0].annotate("stock: out of memory at 128K", (128, 23.6), ha="right", fontsize=8, color="#7f7f7f")
    ax[0].axhline(24, color="k", lw=.6, ls=":"); ax[0].axhline(22, color="g", lw=.6, ls="--"); ax[0].text(9, 22.1, "22 GiB target", color="g", fontsize=8)
    ax[0].set_xscale("log", base=2); ax[0].set_xlabel("context [K tokens]"); ax[0].set_ylabel("peak resident VRAM [GiB] (DFlash, drm fdinfo)"); ax[0].set_title("KV memory scaling: peak VRAM vs context"); ax[0].legend(fontsize=7)
    ax[1].set_xscale("log", base=2); ax[1].set_xlabel("context [K tokens]"); ax[1].set_ylabel("decode tok/s (probabilistic DFlash, T=1)"); ax[1].set_title("Long-context DFlash decode (1 run/point)"); ax[1].legend(fontsize=7)
    save(fig, "kv_memory_scaling_and_long_context")
kv_figs()

def mp_figs():
    D4 = D.replace("xe2_bline", "xe2_mixed_precision")
    def rd(n):
        f = f"{D4}/{n}.jsonl"
        return [json.loads(l) for l in open(f)] if os.path.exists(f) else []
    ab = rd("ablation")
    if ab:
        T = ["gate", "up", "down", "q", "k", "v", "o", "ag"]; G = [f"{a}-{min(a + 3, 51)}" for a in range(0, 52, 4)]
        M = np.full((len(T), len(G)), np.nan)
        for r in ab:
            if "@" in r["name"] and r["name"].split("@")[0] in T and "-" in r["name"]:
                M[T.index(r["name"].split("@")[0]), G.index(r["name"].split("@")[1])] = r["kl_mean"] * 1e5
        fig, ax = plt.subplots(figsize=(11, 4.2)); im = ax.imshow(M, aspect="auto", cmap="viridis_r" if False else "magma_r")
        ax.set_xticks(range(len(G))); ax.set_xticklabels(G, rotation=45, fontsize=7); ax.set_yticks(range(len(T))); ax.set_yticklabels(T)
        for i in range(len(T)):
            for j in range(len(G)): ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=6, color="w" if M[i, j] > np.nanmax(M) * .5 else "k")
        ax.set_xlabel("transformer layers (group of 4)"); ax.set_ylabel("matrix"); ax.set_title("Layer-wise quantization sensitivity: mean KL x1e-5 when only this matrix group runs W4A8 (6 prompts, chunk 256)")
        fig.colorbar(im, ax=ax, label="mean KL x1e-5"); save(fig, "layerwise_quantization_sensitivity")
    gr = rd("greedy_opt"); gh = rd("greedy_held"); tg = {r["name"]: r for r in rd("typegain")}
    if gr:
        fig, ax = plt.subplots(figsize=(7.5, 4.6))
        for rows, lab, c in [(gr, "greedy order, optimisation prompts (6)", "#1f77b4"), (gh, "greedy order, held-out prompts (12)", "#d62728")]:
            if not rows: continue
            b = next((r["prefill_ms_total"] for r in rows if r["name"] == "none"), None)
            if b is None: b = next(r["prefill_ms_total"] for r in ab if r["name"] == "none")
            pts = [(r["kl_mean"], b / r["prefill_ms_total"]) for r in rows if r["name"].startswith("greedy")]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color=c, label=lab)
            for r in rows:
                if r["name"] in ("gate+up", "all"): ax.plot([r["kl_mean"]], [b / r["prefill_ms_total"]], "s" if r["name"] == "all" else "^", color=c, mfc="none", label=f"{r['name']} ({'held-out' if rows is gh else 'opt'})")
        ax.axvline(0.001, color="g", ls="--", lw=1); ax.text(0.00102, 1.02, "KL 0.001", color="g", fontsize=8)
        ax.set_xlabel("mean KL vs stock path"); ax.set_ylabel("prefill speed-up (chunk 256, same prompts)"); ax.set_title("Mixed-precision W4A8: performance-accuracy frontier"); ax.legend(fontsize=6); save(fig, "mixed_precision_frontier")
mp_figs()

def gemm_map():
    D5 = D.replace("xe2_bline", "xe2_gemm_dispatch"); f = f"{D5}/sweep.jsonl"
    if not os.path.exists(f): return
    R = collections.defaultdict(dict)
    for l in open(f):
        r = json.loads(l); R[int(r["chunk"])][r["name"]] = r["prefill_ms_total"]
    Ns = sorted(R); rows = ["gate+up", "down", "attn"]; M = np.array([[R[n]["none"] / R[n][k] for n in Ns] for k in rows])
    fig, ax = plt.subplots(figsize=(11, 3.2)); im = ax.imshow(M, aspect="auto", cmap="RdYlGn", vmin=0.8, vmax=1.5)
    ax.set_xticks(range(len(Ns))); ax.set_xticklabels(Ns, fontsize=8); ax.set_yticks(range(3)); ax.set_yticklabels(["gate+up", "down", "q,k,v,o,attn-gate"])
    for i in range(3):
        for j in range(len(Ns)): ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7)
    ax.set_xlabel("GEMM columns N (= prefill chunk / verify rows)"); ax.set_title("GEMM dispatch map: E2E prefill speed-up of the W4A8 route over the stock route (>1 = W4A8 wins)"); fig.colorbar(im, ax=ax); save(fig, "gemm_dispatch_map")
gemm_map()

def draft_fig():
    j = json.load(open(f"{D.replace('xe2_bline', 'xe2_spec')}/p5_draft_latency.json")); c = j["configs"]["TILE attention for GQA<8 (adopted)"]
    f = f"{D.replace('xe2_bline', 'xe2_draft_latency')}/propose_ms_layer_aware_kv.jsonl"
    R = collections.defaultdict(list)
    for l in open(f):
        r = json.loads(l); R[(r["cfg"].split()[0].replace("KV_WIN_SLOTS=", ""), r["ctx"])].append(r["propose_ms"])
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    parts = [("weight GEMMs (42 launches, ~390 GB/s)", c["weights_gemm"]), ("selector sgemm (fp32)", c["selector_sgemm"]), ("attention", c["attention"]), ("elementwise / small kernels", c["elementwise_other"]), ("device idle in span", c["idle_in_span"])]
    b = 0
    for n, v in parts: ax[0].bar(0, v, bottom=b, label=f"{n}: {v:.2f} ms"); b += v
    ax[0].axhline(10, color="r", ls="--", lw=1); ax[0].text(0.45, 10.1, "10 ms goal", color="r", fontsize=8); ax[0].set_xticks([0]); ax[0].set_xticklabels(["one draft call (unitrace, 2K ctx,\nround 3; host time 11.3 ms)"]); ax[0].set_ylabel("ms"); ax[0].legend(fontsize=7, loc="upper right"); ax[0].set_title("Draft latency breakdown (device timeline)")
    labs = {"0": "flat KV", "2816": "layer-aware KV, 2816 slots", "4096": "layer-aware KV, 4096 slots"}
    for i, k in enumerate(["0", "2816", "4096"]):
        ax[1].bar(np.arange(2) + (i - 1) * 0.27, [np.mean(R[(k, c2)]) for c2 in ["8k", "16k"]], 0.27, label=labs[k])
    ax[1].axhline(10, color="r", ls="--", lw=1); ax[1].set_xticks([0, 1]); ax[1].set_xticklabels(["8K", "16K"]); ax[1].set_ylabel("host propose ms (mean of 2 runs)"); ax[1].set_title("Measured propose latency vs KV layout"); ax[1].legend(fontsize=7)
    save(fig, "draft_latency_breakdown")
draft_fig()
