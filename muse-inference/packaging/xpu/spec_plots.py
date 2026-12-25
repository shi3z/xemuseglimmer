#!/usr/bin/env python3
"""Graphs for the speculative-sampling study (English labels). usage: spec_plots.py <data dir> <img dir>  (run with the venv python -I)"""
import json, os, re, sys
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D, I = sys.argv[1:3]; os.makedirs(I, exist_ok=True)
C = {"32": "#7f7f7f", "12": "#1f77b4", "8": "#d62728"}
def save(fig, n): fig.tight_layout(); fig.savefig(f"{I}/{n}.png", dpi=140); fig.savefig(f"{I}/{n}.svg"); plt.close(fig)
def load(f): return [json.loads(l) for l in open(f"{D}/{f}")]
def kl(r):
    m = re.search(r"verify vs plain \(identical context\): (\{.*\})", r.get("compare", "")); 
    return eval(m[1]) if m else None
# --- MIN_Q comparison: decode tok/s and teacher-forced KL, n_draft 15 and 7
def minq_fig():
    fig, ax = plt.subplots(2, 2, figsize=(11, 7))
    for col, (f, nd) in enumerate((("p1_minq_nd15.jsonl", 15), ("p1_minq_nd7.jsonl", 7))):
        rs = load(f); ctxs = ["8k", "16k", "30k"]; w = 0.26
        plain = {r["ctx"]: r["tok_s"] for r in rs if r.get("mode") == "plain"}
        for i, mq in enumerate((32, 12, 8)):
            v = [next(r["tok_s"] for r in rs if r.get("mode") == "dflash" and r["ctx"] == c and r["minq"] == mq) for c in ctxs]
            ax[0][col].bar([x + (i - 1) * w for x in range(3)], v, w, label=f"MIN_Q={mq}" + (" (stock)" if mq == 32 else ""), color=C[str(mq)])
        ax[0][col].plot(range(3), [plain[c] for c in ctxs], "k_", ms=28, mew=2, label="plain decode")
        ax[0][col].set_xticks(range(3)); ax[0][col].set_xticklabels(ctxs); ax[0][col].set_ylabel("decode tok/s (greedy)"); ax[0][col].set_title(f"DFlash n_draft={nd}"); ax[0][col].set_ylim(0, ax[0][col].get_ylim()[1] * 1.3); ax[0][col].legend(fontsize=8, ncol=2, loc="upper center")
        for i, mq in enumerate((32, 12, 8)):
            v = []
            for c in ctxs:
                k = kl(next(r for r in rs if r.get("mode") == "dflash" and r["ctx"] == c and r["minq"] == mq)); v.append(k["kl_mean"] if k else float("nan"))
            ax[1][col].bar([x + (i - 1) * w for x in range(3)], v, w, color=C[str(mq)])
        ax[1][col].set_yscale("log"); ax[1][col].set_xticks(range(3)); ax[1][col].set_xticklabels(ctxs); ax[1][col].set_ylabel("mean KL(plain || verify) [nats]"); ax[1][col].set_title("teacher-forced logit error vs plain decode")
    fig.suptitle("Attention dispatch threshold MIN_Q: stock 32 vs 12 vs 8 (single run, 96 new tokens; KL at 16k nd7 MIN_Q=8 uses only 13 pre-divergence rows)"); save(fig, "minq_comparison")
if os.path.exists(f"{D}/p1_minq_nd7.jsonl"): minq_fig()
