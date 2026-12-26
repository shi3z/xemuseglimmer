#!/usr/bin/env python3
"""Summarise closed_loop.py output. usage: cl_analyze.py cl.jsonl [out.json]"""
import json, sys, collections, statistics as st
R = [json.loads(l) for l in open(sys.argv[1])]
def pct(v, p): v = sorted(v); return v[min(len(v) - 1, int(round(p / 100 * (len(v) - 1))))] if v else float("nan")
G = collections.defaultdict(list)
for r in R: G[(r["ctx"], r["config"])].append(r)
out = []
for (ctx, cfg), rs in sorted(G.items()):
    turns = [t for r in rs for t in r["turn_log"]]; lat = [(t["prefill_ms"] + t["decode_ms"]) / 1000 for t in turns]
    dec = [t for t in turns if t["completion_tokens"] > 30]
    row = dict(ctx=ctx, config=cfg, episodes=len(rs), success=sum(r["success"] for r in rs) / len(rs), turns=len(turns), valid_call=sum(t["valid_call"] for t in turns) / len(turns),
               wall_median_s=st.median(r["wall_s"] for r in rs), wall_mean_s=st.mean(r["wall_s"] for r in rs), turn_p50=pct(lat, 50), turn_p95=pct(lat, 95), turn_p99=pct(lat, 99),
               ttft_p50=pct([t["prefill_ms"] / 1000 for t in turns[1:]] or [0], 50), ttft_p95=pct([t["prefill_ms"] / 1000 for t in turns[1:]] or [0], 95),
               gen_tokens_per_ep=st.mean(r["gen_tokens"] for r in rs), tok_s=sum(t["completion_tokens"] for t in dec) / max(1e-9, sum(t["decode_ms"] for t in dec) / 1000),
               ms_per_gen_token=1000 * sum(r["wall_s"] for r in rs) / max(1, sum(r["gen_tokens"] for r in rs)), retries=sum(r["retries"] for r in rs), vram_peak_gib=max(r["vram_peak_mib"] for r in rs) / 1024)
    out.append(row)
    print("%5d %-24s ep %2d succ %4.0f%% valid %4.0f%% wall med %6.1fs mean %6.1fs | turn p50 %5.2f p95 %5.2f p99 %5.2f | prefill p50 %5.2f p95 %5.2f | dec %5.1f tok/s | %5.1f gen tok/ep | %5.1f ms/gen-tok | retry %d | %.2f GiB" % (
        ctx, cfg, len(rs), 100 * row["success"], 100 * row["valid_call"], row["wall_median_s"], row["wall_mean_s"], row["turn_p50"], row["turn_p95"], row["turn_p99"], row["ttft_p50"], row["ttft_p95"], row["tok_s"], row["gen_tokens_per_ep"], row["ms_per_gen_token"], row["retries"], row["vram_peak_gib"]))
if len(sys.argv) > 2: json.dump(out, open(sys.argv[2], "w"), indent=1)
