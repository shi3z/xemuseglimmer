import csv, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
rows = list(csv.DictReader(open("results/phase1_tensor_grid.csv")))
col = {"int8": "#888", "int4s": "#1f77b4", "int4a": "#17becf", "bc5u_raw": "#d62728", "bc5s_raw": "#ff7f0e", "bc5u_scale": "#9467bd", "bc5s_scale": "#2ca02c", "bc5s_kvshared": "#8c564b"}
fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
for ax, lay in zip(axs, ["token", "channel", "mixed"]):
    for m in col:
        pts = sorted([(float(r["bits_per_value"]), float(r["attn_rel"]), r["group"]) for r in rows if r["method"] == m and r["layout"] == lay])
        if not pts: continue
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-" if len(pts) > 1 else "s", color=col[m], label=m, ms=5)
        if m in ("bc5s_scale", "int4s") and len(pts) > 1:
            for p in pts: ax.annotate("G" + p[2], (p[0], p[1]), fontsize=6, xytext=(2, 3), textcoords="offset points")
    ax.set_title(f"layout: {lay}"); ax.set_xlabel("bits per value (incl. FP16 side data)"); ax.set_xlim(3.9, 6.1); ax.grid(alpha=.3)
axs[0].set_ylabel("attention-output relative error (real Q, 28 layers)"); axs[2].legend(fontsize=7)
fig.suptitle("Qwen2.5-1.5B KV, 1024 tokens: attention error vs storage cost (lower-left is better)"); fig.tight_layout()
fig.savefig("figs/phase1_attn_error_vs_bits.png", dpi=140); fig.savefig("figs/phase1_attn_error_vs_bits.svg")
try:
    pr = list(csv.DictReader(open("results/phase1_ppl_kl.csv")))
    fig, ax = plt.subplots(figsize=(10, 4.8)); lab = [f"{r['method']}\n{r['layout']} G{r['group']}" for r in pr]
    ax.bar(range(len(pr)), [float(r["kl_vs_unquantised"]) for r in pr], color="#4c72b0"); ax.set_xticks(range(len(pr))); ax.set_xticklabels(lab, fontsize=6, rotation=60, ha="right")
    ax.set_ylabel("logits KL(unquantised || quantised-KV)"); ax.set_title("KL on 3x1024 tokens (PPL: " + ", ".join(f"{float(r['ppl']):.2f}" for r in pr[:3]) + " ...)"); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig("figs/phase1_kl.png", dpi=140); fig.savefig("figs/phase1_kl.svg")
except FileNotFoundError: pass
