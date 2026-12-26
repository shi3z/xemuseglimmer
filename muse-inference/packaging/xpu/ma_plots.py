#!/usr/bin/env python3
"""Multi-agent figures. usage: ma_plots.py summary.json outdir   (summary.json from bench/ma_analyze.py)"""
import json, sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
S = json.load(open(sys.argv[1])); O = sys.argv[2]
def save(fig, n): fig.tight_layout(); [fig.savefig(f"{O}/{n}.{e}", dpi=140) for e in ("png", "svg")]; plt.close(fig)
def sel(prefix, mode): return sorted([s for s in S if s["name"].startswith(prefix) and s["mode"] == mode and "failed" not in s], key=lambda s: (s["agents"], s["share"], s["ctx"]))
def failed(prefix, mode): return [s for s in S if s["name"].startswith(prefix) and s["mode"] == mode and "failed" in s or (s["name"].startswith(prefix) and s["name"].split("_")[1] == mode and s.get("errors", 0) > 0 and "failed" not in s)]
C = {"shared": "tab:blue", "independent": "tab:red"}; L = {"shared": "shared prefix KV (prefix cache, single-flight seed + fork)", "independent": "independent sessions (no prefix cache)"}
# 1 throughput scaling
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
for m in ("shared", "independent"):
    r = sel("A_", m); n = [s["agents"] for s in r]
    ax[0].plot(n, [s["agg_tok_s_total"] for s in r], "o-", color=C[m], label=L[m]); ax[1].plot(n, [s["wall_total_s"] for s in r], "o-", color=C[m]); ax[2].plot(n, [s["peak_vram_gib"] for s in r], "o-", color=C[m])
for a in ax: a.set_xscale("log", base=2); a.set_xlabel("number of agents")
ax[0].set_ylabel("aggregate generated tokens/s (incl. seed prefill)"); ax[1].set_ylabel("wall time of the whole workload, s"); ax[1].set_yscale("log"); ax[2].set_ylabel("peak VRAM, GiB"); ax[2].axhline(24, color="k", ls=":"); ax[0].legend(fontsize=7)
ax[0].set_title("Multi-agent throughput scaling (8K ctx, 90% shared, 3 turns x 64 tokens)", fontsize=8.5); ax[1].set_title("Task completion time vs number of agents", fontsize=9); ax[2].set_title("Peak VRAM (missing point = did not run)", fontsize=9)
save(fig, "multi_agent_throughput_scaling")
# 2 shared vs independent KV memory
fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
for m in ("shared", "independent"):
    r = sel("A_", m); ax[0].plot([s["agents"] for s in r], [s["peak_vram_gib"] for s in r], "o-", color=C[m], label=L[m])
    r2 = sel("A_", m); ax[1].plot([s["agents"] for s in r2], [s["prefilled_tokens"] / 1000 for s in r2], "o-", color=C[m])
ax[0].axhline(24, color="k", ls=":"); ax[0].set_xscale("log", base=2); ax[0].set_xlabel("number of agents"); ax[0].set_ylabel("peak resident VRAM, GiB (weights ~ 16.3 GiB at 1 agent)"); ax[0].set_title("Shared vs independent KV memory", fontsize=10); ax[0].legend(fontsize=7)
ax[1].set_xscale("log", base=2); ax[1].set_yscale("log"); ax[1].set_xlabel("number of agents"); ax[1].set_ylabel("prompt tokens actually prefilled, thousands"); ax[1].set_title("Prefill work (reuse ratio 91-95% shared vs 33-66% independent)", fontsize=10)
save(fig, "shared_vs_independent_kv_memory")
# 3 sharing ratio vs throughput
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
for m in ("shared", "independent"):
    r = sel("B_", m); x = [100 * s["share"] for s in r]
    ax[0].plot(x, [s["agg_tok_s_total"] for s in r], "o-", color=C[m], label=L[m]); ax[1].plot(x, [s["peak_vram_gib"] for s in r], "o-", color=C[m]); ax[2].plot(x, [100 * s["reuse_ratio"] for s in r], "o-", color=C[m])
ax[0].set_ylabel("aggregate tokens/s (8 agents, 8K context)"); ax[1].set_ylabel("peak VRAM, GiB"); ax[2].set_ylabel("prompt tokens reused, %")
for a in ax: a.set_xlabel("context sharing ratio, % of each agent's context identical")
ax[0].legend(fontsize=7); ax[0].set_title("Context sharing ratio vs throughput", fontsize=10)
save(fig, "context_sharing_ratio_vs_throughput")
# 4 context size
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for m in ("shared", "independent"):
    r = sel("C_", m); x = [s["ctx"] / 1000 for s in r]; ax[0].plot(x, [s["wall_total_s"] for s in r], "o-", color=C[m], label=L[m]); ax[1].plot(x, [s["peak_vram_gib"] for s in r], "o-", color=C[m])
ax[0].set_xlabel("common context, K tokens (4 agents, 90% shared)"); ax[0].set_ylabel("workload wall time, s"); ax[0].set_yscale("log"); ax[0].legend(fontsize=7); ax[1].set_xlabel("common context, K tokens"); ax[1].set_ylabel("peak VRAM, GiB"); ax[1].axhline(24, color="k", ls=":")
ax[0].set_title("Task completion vs shared context size", fontsize=10)
save(fig, "multi_agent_context_size")
