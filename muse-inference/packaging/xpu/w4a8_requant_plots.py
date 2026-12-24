#!/usr/bin/env python3
"""Graphs of the W4A8 re-quantisation experiment. usage: w4a8_requant_plots.py <data dir> <img dir>"""
import json, sys
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d, out = sys.argv[1:3]
def save(fig, n):
    for e in ("png", "svg"): fig.savefig(f"{out}/{n}.{e}", dpi=140, bbox_inches="tight")
    plt.close(fig)
rq = {(r["name"], r["act"]): r for r in json.load(open(f"{d}/microbench_real_layer0_up.json"))}
qe = {j["name"]: j for j in map(json.loads, open(f"{d}/quality_fakeq_all_matrices.jsonl"))}
cl = {j["name"]: j for j in map(json.loads, open(f"{d}/quality_fakeq_by_matrix_class.jsonl"))}
LIB = {128: 1.71, 512: 2.44, 1024: 4.03, 2048: 7.54}            # library path, same shape (docs/xe2.md)
EXACT = {128: 0.76, 512: 3.06, 1024: 6.32, 2048: 12.81}          # exact W4A8 on unchanged Q4_K (previous experiment, 6656x19968)
# 1. end to end performance of the GEMM
fig, ax = plt.subplots(figsize=(8, 4.4)); Ns = ["128", "512", "1024", "2048"]; w = 0.15
series = [("FP16 library (current)", [LIB[int(n)] for n in Ns]), ("W4A8 exact on Q4_K (no re-quantisation)", [EXACT[int(n)] for n in Ns]),
          ("W4A8 per-row, per-token act", [rq[("row_asym", "token")]["perf"][n]["total_ms"] for n in Ns]), ("W4A8 per-row, block act", [rq[("row_asym", "block")]["perf"][n]["total_ms"] for n in Ns]),
          ("W4A8 group 256", [rq[("g256_asym", "block")]["perf"][n]["total_ms"] for n in Ns]), ("W4A8 group 64", [rq[("g64_asym", "block")]["perf"][n]["total_ms"] for n in Ns])]
for i, (lab, v) in enumerate(series): ax.bar([x + (i - 2.5) * w for x in range(4)], v, w, label=lab)
ax.set_xticks(range(4)); ax.set_xticklabels([f"N={n}" for n in Ns]); ax.set_ylabel("time (ms), 6656 x 19968, incl. activation quantisation"); ax.set_yscale("log"); ax.legend(fontsize=7); ax.grid(alpha=.3, axis="y")
ax.set_title("FP16 vs. W4A8 End-to-End GEMM Performance (real layer-0 FFN weights)"); save(fig, "w4a8_requant_e2e_gemm")
# 2. granularity vs accuracy
fig, ax = plt.subplots(figsize=(7.5, 4.4)); gs = [("g32", 32), ("g64", 64), ("g128", 128), ("g256", 256), ("row", 6656)]
ax.plot([g for _, g in gs], [qe[f"{n}_asym"]["kl_mean"] if n != "row" else qe["row_asym"]["kl_mean"] for n, _ in gs], "o-", label="weights re-quantised to 4 bit (asymmetric), fp16 activations")
ax.axhline(qe["act_block"]["kl_mean"], color="C1", ls="--", label="activations only: int8 per 256 values (weights unchanged)")
ax.axhline(qe["act_token"]["kl_mean"], color="C3", ls="--", label="activations only: int8 per token")
ax.axhline(1e-3, color="k", ls=":", label="acceptance limit (mean KL 0.001)")
ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xlabel("weight scale group size (values)"); ax.set_ylabel("mean KL vs current model (greedy rows)"); ax.grid(alpha=.3, which="both"); ax.legend(fontsize=7)
ax.set_title("Quantization Granularity vs. Accuracy"); save(fig, "w4a8_requant_granularity_vs_accuracy")
# 3. Pareto
pts = [("FP16 library", 7.54, 0.0), ("exact W4A8 on Q4_K, int8 act per 256", 12.81, qe["act_block"]["kl_mean"]), ("row asym + token act", rq[("row_asym", "token")]["perf"]["2048"]["total_ms"], qe["row_asym_act_token"]["kl_mean"]),
       ("row asym + block act", rq[("row_asym", "block")]["perf"]["2048"]["total_ms"], qe["row_asym"]["kl_mean"]), ("row sym + block act", rq[("row_sym", "block")]["perf"]["2048"]["total_ms"], qe["row_sym"]["kl_mean"]),
       ("group 256", rq[("g256_asym", "block")]["perf"]["2048"]["total_ms"], qe["g256_asym"]["kl_mean"]), ("group 128", rq[("g128_asym", "block")]["perf"]["2048"]["total_ms"], qe["g128_asym"]["kl_mean"]),
       ("group 64", rq[("g64_asym", "block")]["perf"]["2048"]["total_ms"], qe["g64_asym"]["kl_mean"]), ("group 32", rq[("g32_asym", "block")]["perf"]["2048"]["total_ms"], qe["g32_asym"]["kl_mean"])]
fig, ax = plt.subplots(figsize=(7.5, 4.6))
for lab, ms, kl in pts: ax.scatter(7.54 / ms, max(kl, 1e-4), s=40); ax.annotate(lab, (7.54 / ms, max(kl, 1e-4)), fontsize=6.5, xytext=(4, 3), textcoords="offset points")
ax.axhline(1e-3, color="k", ls=":"); ax.axvline(1.0, color="gray", ls=":"); ax.set_yscale("log"); ax.set_xlabel("GEMM speed relative to the FP16 library (N=2048, higher is faster)"); ax.set_ylabel("mean KL (FP16 library = 0, plotted at 1e-4)"); ax.grid(alpha=.3, which="both")
ax.set_title("Performance-Accuracy Pareto Frontier (nothing is both faster and below the KL limit)"); save(fig, "w4a8_requant_pareto")
# 4. sensitivity by matrix class
names = [("6656x256", "K/V proj."), ("6656x4096", "Q-like proj."), ("4096x6656", "O proj."), ("6656x19968", "FFN up/gate"), ("19968x6656", "FFN down")]
fig, ax = plt.subplots(figsize=(8, 4.2)); x = range(len(names))
ax.bar([i - .2 for i in x], [cl[f"cls_{s}_g64"]["kl_mean"] for s, _ in names], .4, label="group 64"); ax.bar([i + .2 for i in x], [cl[f"cls_{s}_row"]["kl_mean"] for s, _ in names], .4, label="per row")
ax.axhline(1e-3, color="k", ls=":", label="limit 0.001"); ax.set_yscale("log"); ax.set_xticks(list(x)); ax.set_xticklabels([f"{l}\n({s})" for s, l in names], fontsize=7); ax.set_ylabel("mean KL when only this matrix class is re-quantised"); ax.legend(fontsize=7); ax.grid(alpha=.3, axis="y")
ax.set_title("Layer-wise (matrix-class) Quantization Sensitivity"); save(fig, "w4a8_requant_sensitivity")
