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

# --- Proposal temperature vs acceptance, and acceptance by draft position (offline, from the DFLASH_QDUMP rows; eval prompts only)
def accept_figs():
    f = f"{D}/qcal.json"
    if not os.path.exists(f): return
    q = json.load(open(f)); cur = q["_curves"]; cols = {"code": "#1f77b4", "json": "#2ca02c", "math": "#9467bd", "prose": "#d62728"}
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for cl, c in cur.items():
        t = sorted(c["tau_curve"], key=float); ax.plot([float(x) for x in t], [c["tau_curve"][x] for x in t], "o-", color=cols[cl], label=cl)
        ax.axhline(q[cl]["delta_eval"], color=cols[cl], ls=":", lw=1); ax.plot([], [], color=cols[cl], ls=":", label=None)
    ax.set_xscale("log"); ax.set_xticks([0.5, 0.7, 1, 1.5, 2, 3]); ax.set_xticklabels(["0.5", "0.7", "1", "1.5", "2", "3"]); ax.set_xlabel("proposal temperature tau_q (q = softmax(scores / (T*tau_q)))")
    ax.set_ylabel("expected per-row acceptance  sum_c min(p_c, q_c)"); ax.set_title("Proposal temperature vs acceptance (held-out prompts, positions 0-6)\ndotted = deterministic (greedy) draft, same rows")
    ax.legend(title="prompt class"); save(fig, "proposal_temperature_vs_acceptance")
    fig, axs = plt.subplots(1, 4, figsize=(14, 3.6), sharey=True)
    for a, cl in zip(axs, cur):
        pt = q[cl]["by_position_tau1"]; pdlt = q[cl]["by_position_delta"]; ks = [k for k in pt if int(k) < 12]
        a.plot([int(k) for k in ks], [pt[k] for k in ks], "o-", color=cols[cl], label="probabilistic (tau_q=1)"); a.plot([int(k) for k in ks], [pdlt[k] for k in ks], "s--", color="gray", label="greedy delta draft")
        a.axhline(cur[cl]["coverage_ceiling"], color="k", lw=0.8, ls=":", label="oracle q=p on the 16 candidates"); a.set_title(cl); a.set_xlabel("draft position (0 = first proposal)"); a.set_ylim(0, 1.02)
    axs[0].set_ylabel("conditional acceptance of the position"); axs[0].legend(fontsize=7, loc="lower left"); fig.suptitle("Acceptance rate by draft position (held-out prompts; each position conditional on reaching it)"); save(fig, "acceptance_by_draft_position")
accept_figs()

def gvp_fig():
    f = f"{D}/p1_multiseed_stats.json"
    if not os.path.exists(f): return
    s = json.load(open(f)); cs = [c for c in ("code", "json", "math", "prose")]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2)); w = 0.36
    for i, (m, col, lab) in enumerate((("delta", "#7f7f7f", "greedy (deterministic) draft"), ("rs@1.0", "#1f77b4", "probabilistic draft (q rejection sampling)"))):
        med = [s[c][m]["median_tps"] for c in cs]; lo = [s[c][m]["median_tps"] - s[c][m]["ci95"][0] for c in cs]; hi = [s[c][m]["ci95"][1] - s[c][m]["median_tps"] for c in cs]
        ax[0].bar([x + (i - 0.5) * w for x in range(4)], med, w, yerr=[lo, hi], capsize=3, color=col, label=lab)
        ax[1].bar([x + (i - 0.5) * w for x in range(4)], [s[c][m]["tok_per_verify"] for c in cs], w, color=col)
    ax[0].set_xticks(range(4)); ax[0].set_xticklabels(cs); ax[0].set_ylabel("decode tok/s (median, 95% bootstrap CI)"); ax[0].legend(fontsize=8)
    ax[0].set_title("Official sampling (T=1, top-p .95, top-k 64), n_draft=7, ~2k ctx")
    ax[1].set_xticks(range(4)); ax[1].set_xticklabels(cs); ax[1].set_ylabel("committed tokens per verification"); p = s["pooled"]
    ax[1].set_title(f"pooled over {p['prompts']} held-out prompts x5 seeds:\nspeedup x{p['speedup']:.2f} (95% CI {p['speedup_ci95'][0]:.2f}-{p['speedup_ci95'][1]:.2f}), tokens/verify x{p['tok_per_verify_ratio']:.2f}")
    save(fig, "greedy_vs_probabilistic_dflash")
gvp_fig()
