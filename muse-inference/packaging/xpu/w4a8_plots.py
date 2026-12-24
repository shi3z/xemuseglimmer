#!/usr/bin/env python3
"""W4A8 integer-DPAS Phase 2 graphs. usage: w4a8_plots.py <data dir> <img dir>"""
import json, re, sys
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d, out = sys.argv[1:3]
def txt(f):
    r = {}
    for l in open(f"{d}/{f}"):
        m = re.search(r'"N":(\d+) "ms":([\d.]+) "tflops":([\d.]+)', l)
        if m: r[int(m[1])] = (float(m[2]), float(m[3]))
    return r
lib, fus = txt("library_fp16_gemm.txt"), txt("fused_fp16_dequant_gemm.txt")
w = {j["N"]: j for j in map(json.loads, open(f"{d}/w4a8_dpas_nb4.jsonl"))}
ab = {j["N"]: j for j in map(json.loads, open(f"{d}/w4a8_ablation_no_unpack.jsonl"))}
Ns = sorted(w)
def save(fig, n):
    for e in ("png", "svg"): fig.savefig(f"{out}/{n}.{e}", dpi=140, bbox_inches="tight")
    plt.close(fig)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].plot(Ns, [lib[n][0] for n in Ns], "o-", label="Q4_K -> FP16 -> oneMKL GEMM (current)")
ax[0].plot(Ns, [fus[n][0] for n in Ns], "s-", label="fused FP16 dequant-GEMM (existing ESIMD)")
ax[0].plot(Ns, [w[n]["total_ms"] for n in Ns], "^-", label="W4A8 integer DPAS (activation quant + GEMM + correction)")
ax[0].set_xscale("log", base=2); ax[0].set_yscale("log"); ax[0].set_xlabel("N (activation columns)"); ax[0].set_ylabel("time (ms), 6656 x 19968 Q4_K"); ax[0].legend(fontsize=7); ax[0].grid(alpha=.3, which="both")
ax[1].plot(Ns, [lib[n][1] for n in Ns], "o-", label="library"); ax[1].plot(Ns, [fus[n][1] for n in Ns], "s-", label="fused FP16")
ax[1].plot(Ns, [w[n]["total_tflops_eff"] for n in Ns], "^-", label="W4A8 end to end"); ax[1].plot(Ns, [ab[n]["gemm_tflops_eff"] for n in Ns], "v--", color="gray", label="W4A8 without weight unpack (ablation, wrong result)")
ax[1].set_xscale("log", base=2); ax[1].set_xlabel("N (activation columns)"); ax[1].set_ylabel("effective TFLOPS (2*K*M*N / time)"); ax[1].legend(fontsize=7); ax[1].grid(alpha=.3)
fig.suptitle("W4A8 Integer DPAS vs FP16 Paths (Q4_K weights kept, Arc Pro B60)"); save(fig, "w4a8_vs_fp16_paths")
