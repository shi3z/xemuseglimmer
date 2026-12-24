#!/usr/bin/env python3
"""Chunk-size graphs. Usage: chunk_plots.py <data dir> <outdir>"""
import json, sys, statistics as st
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d, out = sys.argv[1:3]
def tps(pref, cs, n, mode):
    f = f"{d}/{pref}_{cs}.jsonl"; R = [json.loads(x) for x in open(f)]
    v = [r for r in R if r["n_target"] == n and r["mode"] == mode and r.get("prompt_tokens") and r["prefill_ms"] > 0]
    return (v[0]["prompt_tokens"] / st.median(r["prefill_ms"] for r in v) * 1000, max(r["vram_peak_mib"] for r in v) / 1024) if v else None
CS = (511, 1024, 2048, 4096); NS = (2048, 8192, 16384, 32768)
def save(fig, n):
    for e in ("png", "svg"): fig.savefig(f"{out}/{n}.{e}", dpi=140, bbox_inches="tight")
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
for mode, pref, a in (("plain", "cs_all", ax[0]), ("dflash", "cs_df", ax[1])):
    for n in NS:
        pts = [(c, tps(pref, c, n, mode)) for c in CS]; pts = [(c, v[0]) for c, v in pts if v]
        a.plot([c for c, _ in pts], [v for _, v in pts], "o-", label=f"{n} tokens")
    a.set_xscale("log", base=2); a.set_xticks(CS); a.set_xticklabels(CS); a.set_xlabel("chunk size (rows per call)"); a.set_ylabel("prefill tok/s"); a.grid(alpha=.3)
    a.set_title(f"DFlash {'off' if mode=='plain' else 'on'}"); a.legend(fontsize=8)
fig.suptitle("Prefill Throughput vs. Chunk Size (warm; 4096 + DFlash at 32768 tokens ran out of VRAM)"); save(fig, "prefill_vs_chunk_size")
fig, ax = plt.subplots(figsize=(7, 4.2))
for c in CS:
    pts = [(n, tps("cs_all", c, n, "plain")) for n in NS]; pts = [(n, v[0]) for n, v in pts if v]
    ax.plot([n for n, _ in pts], [v for _, v in pts], "o-", label=f"chunk {c}")
ax.set_xscale("log", base=2); ax.set_xlabel("prompt tokens (approx.)"); ax.set_ylabel("prefill tok/s"); ax.grid(alpha=.3); ax.legend(); ax.set_title("Before (chunk 511) vs. After (chunk 2048)"); save(fig, "before_vs_after_chunk")
fig, ax = plt.subplots(figsize=(7, 4.2))
for mode, pref in (("plain", "cs_all"), ("dflash", "cs_df")):
    pts = [(c, tps(pref, c, 16384, mode)) for c in CS]; ax.plot(CS, [v[1] for c, v in pts], "o-", label=f"DFlash {'off' if mode=='plain' else 'on'}, 14.5k-token prompt")
ax.axhline(24, color="r", ls=":"); ax.set_xscale("log", base=2); ax.set_xticks(CS); ax.set_xticklabels(CS); ax.set_xlabel("chunk size"); ax.set_ylabel("peak VRAM (GiB)"); ax.legend(fontsize=8); ax.grid(alpha=.3); ax.set_title("Peak VRAM vs. Chunk Size"); save(fig, "peak_vram_vs_chunk_size")
# final before/after (Round 5 recommended configuration), data from final_{before,after}.jsonl
def _load(f):
    d = {}
    for l in open(f):
        r = json.loads(l)
        if r.get("prompt_tokens") and r["prefill_ms"] > 0: d.setdefault((r["mode"], r["n_target"]), []).append(r)
    return d
if len(sys.argv) > 3:
    B, A = _load(f"{d}/final_before.jsonl"), _load(f"{d}/final_after.jsonl")
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    for mode, mk in (("plain", "o"), ("dflash", "s")):
        ns = sorted(n for (m, n) in B if m == mode and (m, n) in A)
        pt = [B[(mode, n)][0]["prompt_tokens"] for n in ns]
        ax.plot(pt, [p / st.median(r["prefill_ms"] for r in B[(mode, n)]) * 1000 for p, n in zip(pt, ns)], mk + "--", color="#d95f02" if mode == "plain" else "#e7a36b", label=f"before, DFlash {'off' if mode=='plain' else 'on'}")
        ax.plot(pt, [p / st.median(r["prefill_ms"] for r in A[(mode, n)]) * 1000 for p, n in zip(pt, ns)], mk + "-", color="#1b9e77" if mode == "plain" else "#7570b3", label=f"after, DFlash {'off' if mode=='plain' else 'on'}")
    ax.axhline(1000, color="k", ls=":", lw=1); ax.set_xscale("log", base=2); ax.set_ylim(0, 1100); ax.set_xlabel("prompt tokens"); ax.set_ylabel("prefill tok/s (warm)"); ax.grid(alpha=.3); ax.legend(fontsize=8)
    ax.set_title("Before vs. After Optimization (chunk 511 -> 2048, activation-convert cache)"); save(fig, "before_vs_after_final")
