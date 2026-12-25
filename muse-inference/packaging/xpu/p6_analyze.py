#!/usr/bin/env python3
"""Agent benchmark summary. usage: p6_analyze.py <agent.jsonl> <out base> """
import json, sys, collections
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
src, outb = sys.argv[1:3]; R = collections.defaultdict(list)
for l in open(src):
    r = json.loads(l); R[(r["ctx"], r["config"])].append(r)
ctxs = [c for c in ["8k", "16k", "32k", "60k"] if any(k[0] == c for k in R)]; cfgs = sorted({k[1] for k in R})
names = {"1_stock": "1 stock", "2_dflash": "2 + prob. DFlash", "3_dflash_w4a8": "3 + W4A8 (gate,up,down)", "4_dflash_w4a8_kv": "4 + layer-aware KV", "5_dflash_w4a8_kv_copy": "5 + copy lookup"}
out = {}
print("ctx   config                    episode_s(mean+-sd)  turn_ok  ep_ok  TTFT p50/p95 ms   incr.prefill med ms  decode tok/s  peak VRAM GiB")
for c in ctxs:
    for g in cfgs:
        v = R.get((c, g))
        if not v: continue
        eps = collections.defaultdict(list)
        for r in v: eps[r["episode"]].append(r)
        et = [sum(r["prefill_ms"] + r["decode_ms"] for r in e) / 1000 for e in eps.values()]; eok = [all(r["ok"] for r in e) for e in eps.values()]
        pf = np.array([r["prefill_ms"] for r in v]); dec = sum(r["completion_tokens"] for r in v) / max(1, sum(r["decode_ms"] for r in v)) * 1000
        d = dict(ep_s=float(np.mean(et)), ep_sd=float(np.std(et)), turn_ok=float(np.mean([r["ok"] for r in v])), ep_ok=float(np.mean(eok)), ttft50=float(np.percentile(pf, 50)), ttft95=float(np.percentile(pf, 95)), prefill_med=float(np.median(pf)), dec=dec, vram=v[0]["vram_peak_mib"] / 1024, n=len(v))
        out[(c, g)] = d
        print(f"{c:5s} {names.get(g, g):25s} {d['ep_s']:6.1f} +- {d['ep_sd']:4.1f}      {d['turn_ok']:.2f}    {d['ep_ok']:.2f}   {d['ttft50']:6.0f}/{d['ttft95']:6.0f}    {d['prefill_med']:6.0f}          {d['dec']:5.1f}        {d['vram']:.2f}")
json.dump({f"{k[0]}|{k[1]}": v for k, v in out.items()}, open(outb + ".json", "w"), indent=1)
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4)); w = 0.8 / len(cfgs)
for i, g in enumerate(cfgs):
    xs = np.arange(len(ctxs)) + (i - (len(cfgs) - 1) / 2) * w
    bars = ax[0].bar(xs, [out.get((c, g), {}).get("ep_s", 0) for c in ctxs], w, yerr=[out.get((c, g), {}).get("ep_sd", 0) for c in ctxs], label=names.get(g, g))
    for b_, c in zip(bars, ctxs):
        if out.get((c, g), {}).get("turn_ok", 1) < 1: b_.set_hatch("//"); ax[0].text(b_.get_x() + b_.get_width() / 2, 1, "FAILED\nturns", ha="center", fontsize=5, color="k")
    ax[1].bar(xs, [out.get((c, g), {}).get("ttft50", 0) for c in ctxs], w, label=names.get(g, g))
    ax[2].bar(xs, [out.get((c, g), {}).get("vram", 0) for c in ctxs], w, label=names.get(g, g))
for a, t, y in zip(ax, ["Agent task completion time (6-turn replay episode, prefill+decode)", "Incremental-turn prefill latency, median", "Peak resident VRAM"], ["seconds per episode (mean of 3, +-sd)", "ms", "GiB"]):
    a.set_xticks(range(len(ctxs))); a.set_xticklabels(ctxs); a.set_xlabel("context before the episode"); a.set_ylabel(y); a.set_title(t, fontsize=9)
ax[0].legend(fontsize=6); fig.tight_layout(); [fig.savefig(f"{outb}.{e}", dpi=140) for e in ("png", "svg")]
