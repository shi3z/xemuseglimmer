#!/usr/bin/env python3
"""OOM-recovery / KV-growth / stability figures. usage: oom_plots.py <data dir> <out dir>  (data dir = docs/data/xe2_oom_recovery)"""
import json, sys, collections
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D, O = sys.argv[1:3]
def save(fig, n): fig.tight_layout(); [fig.savefig(f"{O}/{n}.{e}", dpi=140) for e in ("png", "svg")]; plt.close(fig)
def series(name): return json.load(open(f"{D}/runs/{name}/vram_series.json"))
def rows(f): return [json.loads(l) for l in open(f"{D}/{f}")]
GIB = 1024.0
# 1. timeline
fig, ax = plt.subplots(figsize=(11, 4.6))
for name, lab in [("rep_flat2_60k", "flat KV, before fix (budget refuses growth)"), ("fixA_flat_60k", "flat KV + graduated headroom"), ("fixB_flat_prealloc_60k", "flat KV + preallocation"), ("ring16384_c512_60k", "layer-aware KV (16384 window slots)")]:
    try: s = series(name)
    except Exception: continue
    t = np.array([x[0] for x in s["series"]]); v = np.array([x[1] for x in s["series"]]) / GIB
    ax.plot(t, v, label=lab, lw=1.6)
    for tm, line, _ in s["marks"]:
        if "completion_tokens=0 " in line + " ": ax.plot([tm], [np.interp(tm, t, v)], "rx", ms=7)
ax.axhline(24.0, color="k", ls=":", lw=1); ax.text(2, 24.05, "24 GiB device", fontsize=8)
ax.set_xlabel("seconds since process start (60K DFlash, 3 episodes of 6 turns, prefix cache on)"); ax.set_ylabel("resident VRAM, GiB (drm fdinfo, 0.2 s)"); ax.set_title("KV growth memory timeline (red x = turn that returned no tokens)"); ax.legend(fontsize=8, loc="lower right")
save(fig, "kv_growth_memory_timeline")
# 2. peak before/after + strategies
S = [("flat, lazy growth\n(before)", "p1m.jsonl", "flat_c512"), ("+ graduated\nheadroom", "p2m.jsonl", "fixA_flat"), ("+ preallocation", "p2m.jsonl", "fixB_flat_prealloc"), ("layer-aware KV\n16384 slots", "p1m.jsonl", "ring16384_c512"), ("layer-aware KV\n4096 slots", "p1m.jsonl", "ring4096_c512")]
fig, ax = plt.subplots(1, 2, figsize=(12, 4.4)); names, peak, okr = [], [], []
for lab, f, cfg in S:
    r = [x for x in rows(f) if x["config"] == cfg]
    if not r: continue
    names.append(lab); peak.append(r[0]["vram_peak_mib"] / GIB); okr.append(100 * sum(x["ok"] for x in r) / len(r))
ax[0].bar(range(len(names)), peak, color="tab:blue"); ax[0].axhline(24, color="k", ls=":"); ax[0].set_xticks(range(len(names))); ax[0].set_xticklabels(names, fontsize=7); ax[0].set_ylabel("peak resident VRAM, GiB"); ax[0].set_ylim(18, 25); ax[0].set_title("Peak VRAM at 60K DFlash (chunk 512)")
for i, p in enumerate(peak): ax[0].text(i, p + 0.05, f"{p:.2f}", ha="center", fontsize=8)
ax[1].bar(range(len(names)), okr, color="tab:green"); ax[1].set_xticks(range(len(names))); ax[1].set_xticklabels(names, fontsize=7); ax[1].set_ylabel("turns that returned a valid tool call, %"); ax[1].set_ylim(0, 105); ax[1].set_title("KV allocation strategy comparison: turns completed (12-18 turns each; failures are mostly explicit refusals)")
ax[1].title.set_fontsize(8)
save(fig, "peak_vram_before_after_and_strategies")
# 3. recovery performance
try:
    rec = rows("recov.jsonl"); base = [x for x in rows("p2m.jsonl") if x["config"] == "fixA_flat"]
    fig, ax = plt.subplots(figsize=(11, 4)); idx = np.arange(len(rec))
    t = [(x["prefill_ms"] + x["decode_ms"]) / 1000 for x in rec]
    ax.bar(idx, t, color=["tab:red" if x["retries"] else "tab:blue" for x in rec]); ax.plot(np.arange(len(base)), [(x["prefill_ms"] + x["decode_ms"]) / 1000 for x in base], "k.-", lw=0.8, label="graduated headroom (no refusal)")
    ax.set_xlabel("turn"); ax.set_ylabel("last attempt, prefill + decode seconds"); ax.set_title("OOM recovery: red = turn refused for device memory, checkpoints evicted, re-sent (retry cost is not in the bar)"); ax.legend(fontsize=8)
    save(fig, "oom_recovery_performance")
except FileNotFoundError: pass
# 4. stability
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
for name, lab in [("soak_flat_60k", "flat KV + preallocation"), ("soak_ring_60k", "layer-aware KV (auto)")]:
    try: s = series(name)
    except Exception: continue
    t = np.array([x[0] for x in s["series"]]); v = np.array([x[1] for x in s["series"]]) / GIB; ax[0].plot(t / 60, v, label=lab)
    ms = s["marks"]; ax[1].plot([m[0] / 60 for m in ms], [m[2] / GIB for m in ms], ".", label=lab)
ax[0].set_xlabel("minutes"); ax[0].set_ylabel("resident VRAM, GiB"); ax[0].set_title("Long-running agent: VRAM vs time (120 turns)"); ax[0].legend(fontsize=8)
ax[1].set_xlabel("minutes"); ax[1].set_ylabel("VRAM at turn end, GiB"); ax[1].set_title("VRAM sampled at each turn end"); ax[1].legend(fontsize=8)
for name, lab in [("soak_flat", "flat KV + preallocation"), ("soak_ring", "layer-aware KV")]:
    r = [x for x in rows("soak.jsonl") if x["config"] == name]
    if not r: continue
    ax[2].plot([(x["prefill_ms"] + x["decode_ms"]) / 1000 for x in r], ".", label=f"{lab}: {sum(x['ok'] for x in r)}/{len(r)} ok, {sum(x['retries'] for x in r)} retries")
ax[2].set_xlabel("turn"); ax[2].set_ylabel("turn time, s"); ax[2].set_title("Per-turn time over the soak run"); ax[2].legend(fontsize=7)
save(fig, "long_running_agent_stability")
