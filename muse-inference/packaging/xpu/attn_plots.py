#!/usr/bin/env python3
"""Attention / mask-skip graphs (PNG+SVG). Usage: attn_plots.py <data dir> <outdir>"""
import json, re, sys, statistics as st
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d, out = sys.argv[1:3]
def save(fig, n):
    for e in ("png", "svg"): fig.savefig(f"{out}/{n}.{e}", dpi=140, bbox_inches="tight")
    plt.close(fig)
# ---- prefill scaling
S = {}
for k, f in (("A", "attn_scaling_A_tile8192_noskip"), ("B", "attn_scaling_B_tile512_noskip"), ("C", "attn_scaling_C_tile512_skip")):
    for l in open(f"{d}/{f}.jsonl"):
        r = json.loads(l)
        if r.get("prompt_tokens") and r["prefill_ms"] > 0: S.setdefault((k, r["n_target"]), []).append(r)
ns = sorted({n for (k, n) in S if k == "C"}); tok = {n: S[("C", n)][0]["prompt_tokens"] for n in ns}
thr = lambda k, n: tok[n] / st.median(r["prefill_ms"] for r in S[(k, n)]) * 1000
fig, ax = plt.subplots(figsize=(7.5, 4.4))
for k, lab, sty in (("A", "no skip, query tile 8192 (before)", "o--"), ("B", "no skip, tile 512", "s--"), ("C", "mask-aware skip, tile 512 (after)", "o-")):
    ax.plot([tok[n] for n in ns], [thr(k, n) for n in ns], sty, label=lab)
ax.set_xscale("log", base=2); ax.set_ylim(0, 820); ax.set_xlabel("prompt tokens"); ax.set_ylabel("prefill tok/s (warm, chunk 2048)"); ax.grid(alpha=.3); ax.legend(fontsize=8); ax.set_title("Prefill Throughput vs. Context Length"); save(fig, "attn_prefill_vs_context")
fig, ax = plt.subplots(figsize=(7.5, 4.4))
ax.plot([tok[n] for n in ns], [thr("C", n) / thr("B", n) for n in ns], "o-", label="vs. same tile size, no skip (B)")
ax.plot([tok[n] for n in ns], [thr("C", n) / thr("A", n) for n in ns], "s--", label="vs. previous default (A)")
ax.axhline(1, color="k", lw=.8); ax.set_xscale("log", base=2); ax.set_xlabel("prompt tokens"); ax.set_ylabel("prefill speedup"); ax.grid(alpha=.3); ax.legend(); ax.set_title("Attention Optimization Speedup (end-to-end prefill)"); save(fig, "attn_speedup")
# ---- fa-stats
blocks = {}; cur = None
for l in open(f"{d}/attn_fa_stats.txt"):
    m = re.match(r"== (\d+) (\w)", l)
    if m: cur = (int(m[1]), m[2]); blocks[cur] = {}; continue
    m = re.match(r"\[fa-stats\] (\w+)\s+calls (\d+)\s+tiles (\d+)\s+skipped (\d+) \(([\d.]+)%\)\s+kv_operand_GB run ([\d.]+) / all ([\d.]+) \(([\d.]+)%\)\s+attention_ms ([\d.]+)", l)
    if m: blocks[cur][m[1]] = dict(tiles=int(m[3]), skipped=int(m[4]), skip_pct=float(m[5]), run=float(m[6]), all=float(m[7]), kv_pct=float(m[8]), ms=float(m[9]))
    m = re.match(r"\[stats\] prompt_tokens=(\d+) prefill_ms=([\d.]+)", l)
    if m and cur: blocks[cur]["ttft"] = float(m[2]); blocks[cur]["pt"] = int(m[1])
cs = sorted({n for n, _ in blocks}); x = [blocks[(n, "C")]["pt"] for n in cs]
fig, ax = plt.subplots(figsize=(7.5, 4.4))
for v, lab, sty in (("B", "no skip", "s--"), ("C", "mask-aware skip", "o-")):
    ax.plot(x, [(blocks[(n, v)]["global"]["ms"] + blocks[(n, v)]["sliding"]["ms"]) / 1000 for n in cs], sty, label=lab)
ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xlabel("prompt tokens"); ax.set_ylabel("attention time per prefill (s, synchronised)"); ax.grid(alpha=.3, which="both"); ax.legend(); ax.set_title("Attention Latency vs. Context Length"); save(fig, "attn_latency_vs_context")
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for a, cls in zip(ax, ("sliding", "global")):
    for v, lab, sty in (("B", "no skip", "s--"), ("C", "mask-aware skip", "o-")):
        a.plot(x, [blocks[(n, v)][cls]["ms"] / 1000 for n in cs], sty, label=lab)
    a.set_xscale("log", base=2); a.set_title(("Sliding-window layers (39 of 52)" if cls == "sliding" else "Global-attention layers (13 of 52)")); a.set_xlabel("prompt tokens"); a.grid(alpha=.3)
ax[0].set_ylabel("attention time per prefill (s)"); ax[0].legend(); fig.suptitle("Sliding Window vs. Global Attention"); save(fig, "attn_sliding_vs_global")
fig, ax = plt.subplots(figsize=(7.5, 4.4))
for cls, col in (("sliding", "#1b9e77"), ("global", "#7570b3")):
    ax.plot(x, [blocks[(n, "C")][cls]["skip_pct"] for n in cs], "o-", color=col, label=f"{cls}: tiles skipped (%)")
    ax.plot(x, [100 - blocks[(n, "C")][cls]["kv_pct"] for n in cs], "s--", color=col, label=f"{cls}: K/V operand bytes saved (%)")
ax.set_xscale("log", base=2); ax.set_xlabel("prompt tokens"); ax.set_ylabel("%"); ax.grid(alpha=.3); ax.legend(fontsize=8); ax.set_title("Masked Tile Skip Ratio"); save(fig, "attn_skip_ratio")
# ---- tile sweep
T = {}
for l in open(f"{d}/attn_tile_sweep.txt"):
    m = re.match(r"n=(\d+) tile=(\d+) ttft_ms=([\d.]+) global_attn_ms=([\d.]+) sliding_attn_ms=([\d.]+)", l)
    if m: T.setdefault(int(m[1]), []).append((int(m[2]), float(m[3]), float(m[4]), float(m[5])))
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for n, pts in sorted(T.items()):
    ax[0].plot([p[0] for p in pts], [p[1] / 1000 for p in pts], "o-", label=f"TTFT, ~{n//1000*1000 if n>=1000 else n} tokens")
    ax[1].plot([p[0] for p in pts], [p[3] / 1000 for p in pts], "o-", label=f"sliding, n={n}"); ax[1].plot([p[0] for p in pts], [p[2] / 1000 for p in pts], "s--", label=f"global, n={n}")
for a in ax: a.set_xscale("log", base=2); a.set_xlabel("query tile rows"); a.grid(alpha=.3); a.legend(fontsize=7)
ax[0].set_ylabel("TTFT (s)"); ax[1].set_ylabel("attention time (s)"); fig.suptitle("Query-Tile Size Sweep (mask-aware skip, 128-key alignment)"); save(fig, "attn_tile_sweep")
# ---- prefix cache 12k
P = {}; cur = None
for l in open(f"{d}/attn_prefix_cache_12k.txt"):
    if l.startswith("=="): cur = "C" if l.strip().endswith("C") else "B"; P[cur] = []; continue
    m = re.search(r"prefill_ms=([\d.]+)", l)
    if m: P[cur].append(float(m[1]))
# order: first (cold, 0 % reuse of the cache), 50, 90, 99, unrelated, identical
hits = [50, 90, 99, 100]; idx = [1, 2, 3, 5]
fig, ax = plt.subplots(figsize=(7.5, 4.4))
for v, lab, sty in (("B", "no skip", "s--"), ("C", "mask-aware skip", "o-")):
    ax.plot(hits, [P[v][i] / 1000 for i in idx], sty, label=lab)
ax.axhline(P["C"][0] / 1000, color="gray", ls=":", label="first request, nothing cached (skip)")
ax.set_yscale("log"); ax.set_xlabel("shared prefix (%) of a ~10.7k-token prompt"); ax.set_ylabel("TTFT (s)"); ax.grid(alpha=.3, which="both"); ax.legend(fontsize=8); ax.set_title("Prefix Cache Hit Rate vs. TTFT (prompt-end checkpoints)"); save(fig, "attn_prefix_cache_hit_vs_ttft")
# ---- raw integer vs fp16 GEMM
fig, ax = plt.subplots(figsize=(6.5, 4)); Ns = [64, 256, 512, 2048]; f16 = [39.6, 90.4, 91.7, 91.9]; i8 = [65.6, 171.4, 175.1, 178.2]
ax.plot(Ns, f16, "o-", label="FP16 (f32 accumulate), TFLOPS"); ax.plot(Ns, i8, "s-", label="INT8 (s32 accumulate), TOPS"); ax.set_xscale("log", base=2); ax.set_xlabel("N (columns)"); ax.set_ylabel("effective throughput"); ax.grid(alpha=.3); ax.legend(); ax.set_title("Raw oneMKL GEMM, 19968x6656 weights: INT8 vs FP16"); save(fig, "int8_vs_fp16_gemm")
