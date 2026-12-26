#!/usr/bin/env python3
"""Summarise multi_agent_bench output. usage: ma_analyze.py ma.jsonl [out.json]. wall_total includes the single-flight seed prefill of the shared prefix."""
import json, sys
R = []
for l in open(sys.argv[1]):
    d = json.loads(l); s = d["summary"]
    if "failed" in s: print("%-28s FAILED: %s" % (s["name"], s["failed"])); R.append(s); continue
    s["wall_total_s"] = s["wall_s"] + s["seed_prefill_s"]; s["agg_tok_s_total"] = s["completion_tokens"] / s["wall_total_s"]; s["peak_vram_gib"] = s["peak_vram_mib"] / 1024
    ag = [r for r in d["rows"] if r["agent"] >= 0]; s["prefilled_tokens"] = sum(r["prefilled_prompt_tokens"] or 0 for r in ag) + sum((r["prefilled_prompt_tokens"] or 0) for r in d["rows"] if r["agent"] == -1)
    s["errors"] = sum(1 for r in ag if r.get("error")); s["finished_turns"] = len([r for r in ag if not r.get("error")]); R.append(s)
    print("%-28s N=%2d share %.2f | wall %6.1fs (incl seed %4.1fs) | agg %6.1f tok/s per-agent %5.2f | task time %6.1fs | peak %5.2f GiB | reuse %4.0f%% prefilled %7d tok | TTFT p50 %5.2f p95 %5.2f p99 %5.2f | err %d" % (
        s["name"], s["agents"], s["share"], s["wall_total_s"], s["seed_prefill_s"], s["agg_tok_s_total"], s["agg_tok_s_total"] / s["agents"], s["task_time_mean"] + s["seed_prefill_s"], s["peak_vram_gib"], 100 * s["reuse_ratio"], s["prefilled_tokens"], s["ttft_p50"] or 0, s["ttft_p95"] or 0, s["ttft_p99"] or 0, s["errors"]))
if len(sys.argv) > 2: json.dump(R, open(sys.argv[2], "w"), indent=1)
