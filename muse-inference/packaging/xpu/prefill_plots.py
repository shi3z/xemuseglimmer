#!/usr/bin/env python3
"""Round-4 graphs (PNG+SVG). Usage: prefill_plots.py <gemm.jsonl> <pf_base.jsonl> <outdir>"""
import json, sys, collections, statistics as st
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
gj, pj, out = sys.argv[1:4]
D = collections.defaultdict(dict)
for l in open(gj):
    r = json.loads(l); D[(r["type"], r["shape"], r["variant"])][r["N"]] = r["tflops"]
def save(fig, name):
    for e in ("png", "svg"): fig.savefig(f"{out}/{name}.{e}", dpi=140, bbox_inches="tight")
    plt.close(fig)
C = {"library": "#d95f02", "fused_default": "#1b9e77", "fused_grf128": "#7570b3", "fused_grf256": "#1b9e77",
     "split_c32_grf256": "#e7298a", "split_c32_grf128": "#999999", "split_c16_grf128": "#bbbbbb"}
LAB = {"library": "FP16 expansion + library GEMM (default N>80)", "fused_default": "fused int8-DPAS (64-column launches)",
       "fused_grf128": "fused, Small GRF (128)", "fused_grf256": "fused, Large GRF (256)",
       "split_c32_grf256": "fused, 32-column mul_mats, Large GRF", "split_c32_grf128": "fused, 32-column mul_mats, Small GRF",
       "split_c16_grf128": "fused, 16-column mul_mats, Small GRF"}
SH = "ffn_up_6656x19968"
# 1 throughput vs batch (Q4_K, Q6_K)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
for a, t in zip(ax, ("q4_K", "q6_K")):
    for v in ("library", "fused_default", "split_c32_grf256"):
        d = D[(t, SH, v)]; a.plot(sorted(d), [d[n] for n in sorted(d)], "o-", color=C[v], label=LAB[v], ms=4)
    a.set_xscale("log", base=2); a.set_title(f"{t}, K=6656 M=19968"); a.set_xlabel("batch columns N"); a.grid(alpha=.3)
ax[0].set_ylabel("effective TFLOPS (2*K*M*N / time, incl. dequant)"); ax[0].legend(fontsize=7)
fig.suptitle("GEMM Throughput vs. Batch Size"); save(fig, "gemm_throughput_vs_batch")
# 2 fused vs unfused, three shapes (Q4_K)
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8), sharey=True)
for a, s in zip(ax, ("ffn_up_6656x19968", "ffn_down_19968x6656", "attn_6656x4096")):
    for v in ("library", "fused_default"):
        d = D[("q4_K", s, v)]; a.plot(sorted(d), [d[n] for n in sorted(d)], "o-", color=C[v], label=LAB[v], ms=4)
    a.axvline(80, color="k", ls=":", lw=1); a.set_xscale("log", base=2); a.set_title("q4_K " + s); a.set_xlabel("N"); a.grid(alpha=.3)
ax[0].set_ylabel("TFLOPS"); ax[0].legend(fontsize=7); fig.suptitle("Fused vs. Unfused Dequantization (dotted: current 80-column switch)"); save(fig, "fused_vs_unfused")
# 3 small vs large GRF
fig, ax = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for a, t in zip(ax, ("q4_K", "q6_K")):
    for v in ("fused_grf128", "fused_grf256"):
        d = D[(t, SH, v)]; a.plot(sorted(d), [d[n] for n in sorted(d)], "o-", color=C[v], label=LAB[v], ms=4)
    a.set_xscale("log", base=2); a.set_title(t); a.set_xlabel("N"); a.grid(alpha=.3)
ax[0].set_ylabel("TFLOPS"); ax[0].legend(fontsize=8); fig.suptitle("Small GRF vs. Large GRF (fused kernel, K=6656 M=19968)"); save(fig, "small_vs_large_grf")
# 4 weight reuse efficiency: weight bytes read from VRAM per useful FLOP relative to the ideal single read
fig, ax = plt.subplots(figsize=(7, 4)); Ns = [16, 32, 64, 96, 128, 192, 256, 512, 1024]
for lab, w, col in (("fused 64-col launches", 64, C["fused_default"]), ("32-col mul_mats", 32, C["split_c32_grf256"]), ("16-col mul_mats", 16, C["split_c16_grf128"])):
    ax.plot(Ns, [1 / (min(n, w) / n * 1.0) if n > w else 1.0 for n in Ns], "o-", color=col, label=f"{lab}: weight reads = ceil(N/{w})", ms=4)
ax.plot(Ns, [1 + 0 * n for n in Ns], "k--", lw=1, label="ideal / library GEMM (1 dequant pass, then FP16 re-read)")
ax.set_xscale("log", base=2); ax.set_yscale("log", base=2); ax.set_xlabel("N"); ax.set_ylabel("quantised-weight reads per matmul"); ax.legend(fontsize=7); ax.grid(alpha=.3)
ax.set_title("Weight Reuse Efficiency (analytic: ceil(N / tile columns))"); save(fig, "weight_reuse_efficiency")
# prefill
R = [json.loads(l) for l in open(pj)]; P = collections.defaultdict(list)
for r in R:
    if "prompt_tokens" in r and r["prefill_ms"] > 0: P[(r["mode"], r["cold"], r["n_target"])].append(r)
def tps(k): v = P[k]; return v[0]["prompt_tokens"], v[0]["prompt_tokens"] / st.median(x["prefill_ms"] for x in v) * 1000
fig, ax = plt.subplots(figsize=(7, 4.2))
for mode, col in (("plain", "#1b9e77"), ("dflash", "#7570b3")):
    ks = sorted(k for k in P if k[0] == mode and not k[1]); ax.plot([tps(k)[0] for k in ks], [tps(k)[1] for k in ks], "o-", color=col, label=f"warm, DFlash {'on' if mode=='dflash' else 'off'}")
ks = sorted(k for k in P if k[0] == "plain" and k[1]); ax.plot([tps(k)[0] for k in ks], [tps(k)[1] for k in ks], "s--", color="#d95f02", label="cold (first request of a process), DFlash off")
ax.axhline(1000, color="k", ls=":", lw=1); ax.text(130, 1010, "1000 tok/s target", fontsize=7)
ax.set_xscale("log", base=2); ax.set_xlabel("prompt tokens"); ax.set_ylabel("prefill tok/s"); ax.set_ylim(0, 1100); ax.grid(alpha=.3); ax.legend(fontsize=8)
ax.set_title("Prefill Throughput vs. Context Length"); save(fig, "prefill_vs_context")
fig, ax = plt.subplots(figsize=(7, 4.2))
ks = sorted(k for k in P if k[0] == "plain" and not k[1]); ax.plot([tps(k)[0] for k in ks], [max(x["vram_peak_mib"] for x in P[k]) / 1024 for k in ks], "o-", label="DFlash off")
ks = sorted(k for k in P if k[0] == "dflash" and not k[1]); ax.plot([tps(k)[0] for k in ks], [max(x["vram_peak_mib"] for x in P[k]) / 1024 for k in ks], "o-", label="DFlash on")
ax.axhline(24, color="r", ls=":"); ax.set_xscale("log", base=2); ax.set_xlabel("prompt tokens"); ax.set_ylabel("peak VRAM (GiB)"); ax.legend(); ax.grid(alpha=.3); ax.set_title("Peak VRAM vs. Context Length (24 GiB card)"); save(fig, "peak_vram_vs_context")
# before/after: time to first token for a 16-token prompt, and 147/1942 tokens with warm-up
fig, ax = plt.subplots(figsize=(7, 4)); lab = ["16 tokens", "147 tokens", "1942 tokens"]
before = [2975, tps(("plain", True, 128))[1] and st.median(x["prefill_ms"] for x in P[("plain", True, 128)]), st.median(x["prefill_ms"] for x in P[("plain", True, 2048)])]
after = [61, st.median(x["prefill_ms"] for x in P[("plain", False, 128)]), st.median(x["prefill_ms"] for x in P[("plain", False, 2048)])]
import numpy as np; x = np.arange(3); ax.bar(x - .18, before, .36, label="first request, no warm-up", color="#d95f02"); ax.bar(x + .18, after, .36, label="after start-up warm-up (MUSE_WARMUP=1)", color="#1b9e77")
ax.set_xticks(x); ax.set_xticklabels(lab); ax.set_ylabel("time to first token (ms)"); ax.set_yscale("log"); ax.legend(fontsize=8); ax.set_title("Before vs. After Optimization (TTFT)"); save(fig, "before_vs_after")
