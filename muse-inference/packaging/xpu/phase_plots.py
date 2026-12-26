#!/usr/bin/env python3
"""Memory / context / slot figures. usage: phase_plots.py <repo docs/data dir> <out dir>"""
import json, sys, collections
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D, O = sys.argv[1:3]
def save(fig, n): fig.tight_layout(); [fig.savefig(f"{O}/{n}.{e}", dpi=140) for e in ("png", "svg")]; plt.close(fig)
GIB = 1024.0
plan = json.load(open(f"{D}/xe2_memory_plan/mem_model.json")); c = plan["coef"]
def alloc_rows(want, cap=1 << 20):
    t = 512
    while t < want: t = t * 2 if t < 8192 else ((t * 5 // 4 + 1023) // 1024) * 1024
    return min(t, cap)
def predict(ctx, ring, dflash, chunk=512, slots=12288, prealloc=False):
    rows = ctx if prealloc else alloc_rows(ctx + 140)
    kt = (rows * 13 + slots * 39) / 1024 if ring else rows * 52 / 1024; kd = (slots * 20 / 1024 if ring else rows * 20 / 1024) if dflash else 0
    comp = 485.7 + (chunk - 512) * 0.2656 + (78.3 if dflash else 0)
    return c["c0"] + c["c_draft"] * dflash + c["k_compute"] * comp + c["k_rows_per_1000"] * rows / 1000 + kt + kd
rows = [json.loads(l) for f in ("ctx_ring.jsonl", "ctx_flat.jsonl") for l in open(f"{D}/xe2_context/{f}")]
for r in rows: r["layout"] = "layer-aware (12288 slots)" if r in rows[:9] else "flat"
# 1. peak vs context
fig, ax = plt.subplots(figsize=(10.5, 5))
xs = np.linspace(8000, 260000, 80); cols = {"plain": "tab:green", "dflash": "tab:blue"}
for ring, ls in ((True, "-"), (False, "--")):
    for dfl in (0, 1):
        ax.plot(xs / 1000, [predict(x, ring, dfl) / GIB for x in xs], ls, color=cols["dflash" if dfl else "plain"], alpha=0.5, lw=1.2)
for r in rows:
    m = "plain" if r["mode"] == "plain" else "dflash"
    ax.plot(r["prompt_tokens"] / 1000, r["vram_peak_mib"] / GIB, "o" if r["layout"].startswith("layer") else "s", color=cols[m], ms=7, mfc=cols[m] if r["mode"] != "delta" else "none")
ax.axhline(24.0, color="k", ls=":"); ax.text(10, 24.05, "24 GiB device (B60)", fontsize=8); ax.set_ylim(17, 26); ax.set_xlabel("context (prompt tokens, thousands)"); ax.set_ylabel("peak resident VRAM, GiB")
ax.set_title("Peak VRAM vs context length (points: measured, one run each; lines: fitted planner model, solid = layer-aware KV, dashed = flat KV)", fontsize=8.5)
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([0], [0], marker="o", color="tab:blue", ls="", label="DFlash, layer-aware KV"), Line2D([0], [0], marker="s", color="tab:blue", ls="", label="DFlash, flat KV"), Line2D([0], [0], marker="o", color="tab:green", ls="", label="plain decode, layer-aware KV"), Line2D([0], [0], marker="s", color="tab:green", ls="", label="plain decode, flat KV")], fontsize=8, loc="upper left")
save(fig, "peak_vram_vs_context_length")
# 2. KV memory breakdown by layer type
fig, ax = plt.subplots(1, 2, figsize=(12, 4.4)); ctxs = [8, 32, 64, 128]
for a, ring, title in ((ax[0], False, "flat KV"), (ax[1], True, "layer-aware KV (12288 window slots)")):
    g = np.array([alloc_rows(x * 1000) * 13 / 1024 for x in ctxs]); s = np.array([(12288 * 39 if ring else alloc_rows(x * 1000) * 39) / 1024 for x in ctxs]); d = np.array([(12288 * 20 if ring else alloc_rows(x * 1000) * 20) / 1024 for x in ctxs])
    a.bar(range(4), g, label="target global layers (13), full context"); a.bar(range(4), s, bottom=g, label="target sliding layers (39)"); a.bar(range(4), d, bottom=g + s, label="DFlash draft layers (20, sliding)")
    for i in range(4): a.text(i, g[i] + s[i] + d[i] + 20, f"{(g[i] + s[i] + d[i]) / GIB:.2f} GiB", ha="center", fontsize=8)
    a.set_xticks(range(4)); a.set_xticklabels([f"{x}K" for x in ctxs]); a.set_ylabel("allocated K/V, MiB (exact sizes: f16, 1 KiB per row per layer)"); a.set_title(title); a.legend(fontsize=7)
save(fig, "kv_memory_breakdown_by_layer_type")
# 3. window slot utilisation
S = collections.defaultdict(list)
for f in ("r4096b.jsonl", "lru.jsonl"):
    for l in open(f"{D}/xe2_layer_kv/stability/{f}"):
        r = json.loads(l); S[r["config"]].append(r)
pts = []
for k, v in S.items():
    n = int("".join(ch for ch in k if ch.isdigit())); pts.append((n, k.startswith("lru"), sum(x["prefill_ms"] for x in v) / 1000, v[0]["vram_peak_mib"] / GIB, sum(x["prefill_ms"] + x["decode_ms"] for x in v) / 2000))
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
for n, lru, pf, pk, ep in sorted(pts):
    ax[0].plot(n, pf, "o" if lru else "s", color="tab:red" if pf > 50 else "tab:green"); ax[1].plot(n, pk, "o" if lru else "s", color="tab:blue"); ax[2].plot(n, ep, "o" if lru else "s", color="tab:purple")
ax[0].set_yscale("log"); ax[0].set_xlabel("window table slots"); ax[0].set_ylabel("sum of prefill time of 12 turns, s (log)"); ax[0].set_title("Prefix reuse survives (green, ~15 s) or is lost (red, re-prefill of 60K)", fontsize=8)
ax[1].set_xlabel("window table slots"); ax[1].set_ylabel("peak VRAM, GiB"); ax[1].set_title("Peak VRAM at 60K (a lost prefix duplicates the global K/V)", fontsize=8)
ax[2].set_xlabel("window table slots"); ax[2].set_ylabel("episode time, s (6 turns)"); ax[2].set_title("Agent episode time (circle = LRU victim policy, square = earlier policy)", fontsize=8)
save(fig, "sliding_window_slot_utilization")
# 4. predicted vs actual
fig, ax = plt.subplots(figsize=(6.4, 5.6)); P = plan["points"]
for p in P:
    isprobe = p["label"].startswith("probe"); ax.plot(p["actual_mib"] / GIB, p["loo_pred_mib"] / GIB, "o" if isprobe else "D", color="tab:gray" if isprobe else "tab:red", ms=5 if isprobe else 7)
lo, hi = 18.5, 25.2; ax.plot([lo, hi], [lo, hi], "k-", lw=0.8); ax.fill_between([lo, hi], [lo - 0.5, hi - 0.5], [lo + 0.5, hi + 0.5], color="k", alpha=0.08)
ax.set_xlabel("measured peak VRAM, GiB"); ax.set_ylabel("leave-one-out predicted peak, GiB"); ax.set_title("Predicted vs actual memory (grey: short-context probes, red: 64K-128K runs; band = +-0.5 GiB)\nleave-one-out rms %.0f MiB, max %.0f MiB" % (plan["loo_rms_mib"], plan["loo_max_abs_mib"]), fontsize=8)
save(fig, "predicted_vs_actual_memory_usage")
# 5. max supported context
def max_ctx(ring, dfl, budget=24000.0):
    lo, hi = 8000, 2_000_000
    for _ in range(40):
        mid = (lo + hi) // 2
        if predict(mid, ring, dfl, prealloc=True) <= budget: lo = mid
        else: hi = mid
    return lo
fig, ax = plt.subplots(figsize=(9, 4.4)); names = ["flat KV\nDFlash", "flat KV\nplain", "layer-aware\nDFlash", "layer-aware\nplain"]; cfg = [(False, 1), (False, 0), (True, 1), (True, 0)]
pred = [max_ctx(r, d) / 1000 for r, d in cfg]
meas = {}
for r in rows:
    key = (r["layout"].startswith("layer"), 0 if r["mode"] == "plain" else 1); meas[key] = max(meas.get(key, 0), r["prompt_tokens"] / 1000)
ax.bar(np.arange(4) - 0.2, pred, 0.4, label="planner estimate (24,000 MiB budget, +-~0.5 GiB model error)"); ax.bar(np.arange(4) + 0.2, [meas.get(k, 0) for k in cfg], 0.4, label="largest context run successfully in this study (not a limit)")
for i, v in enumerate(pred): ax.text(i - 0.2, v + 2, f"{v:.0f}K", ha="center", fontsize=8)
for i, k in enumerate(cfg): ax.text(i + 0.2, meas.get(k, 0) + 2, f"{meas.get(k, 0):.0f}K", ha="center", fontsize=8)
ax.set_xticks(range(4)); ax.set_xticklabels(names); ax.set_ylabel("context, thousands of tokens"); ax.set_title("Maximum supported context on one B60 (estimate vs largest verified run)"); ax.legend(fontsize=7)
save(fig, "maximum_supported_context_length")
print({str(k): v for k, v in zip(names, pred)})
