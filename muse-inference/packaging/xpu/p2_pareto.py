#!/usr/bin/env python3
"""Sensitivity-based greedy search over (matrix type, layer group) W4A8 selections.
  gains <ablation.jsonl> <typegain.jsonl> <out cfgs.json> [step=6]   build greedy-prefix configs (items sorted by single-group KL per unit of prefill gain)
usage: p2_pareto.py gains ablation.jsonl typegain.jsonl out.json [step]"""
import json, re, sys, collections
ab = {}; 
for l in open(sys.argv[2]):
    r = json.loads(l); ab[r["name"]] = r
base_ms = ab["none"]["prefill_ms_total"]
tg = {}
for l in open(sys.argv[3]):
    r = json.loads(l); tg[r["name"].split("@")[0]] = base_ms - r["prefill_ms_total"]   # seconds saved by the whole type at all layers (6 prompts)
items = []
for n, r in ab.items():
    m = re.match(r"(\w+)@(\d+)-(\d+)$", n)
    if not m: continue
    t, a, b = m[1], int(m[2]), int(m[3]); gain = max(tg.get(t, 0) * (b - a + 1) / 52, 1.0)   # ms saved by this group (model: even across layers)
    items.append(dict(type=t, a=a, b=b, kl=max(r["kl_mean"], 1e-6), gain=gain, ratio=max(r["kl_mean"], 1e-6) / gain))
import os
keep = os.environ.get("TYPES", "gate,up,down,o,q,k,v,ag").split(","); items = [x for x in items if x["type"] in keep]
items.sort(key=lambda x: x["ratio"])
step = int(sys.argv[5]) if len(sys.argv) > 5 else 6; cfgs = []; cum_kl = cum_gain = 0
for i in range(step, len(items) + 1, step):
    sel = items[:i]; rules = collections.defaultdict(list)
    for x in sel: rules[(x["a"], x["b"])].append(x["type"])
    txt = ";".join(f"{','.join(ts)}@{a}-{b}" for (a, b), ts in sorted(rules.items()))
    pk = sum(x["kl"] for x in sel); pg = sum(x["gain"] for x in sel)
    cfgs.append(dict(name=f"greedy{i}", rules=txt, pred_kl=pk, pred_gain_ms=pg))
json.dump(cfgs, open(sys.argv[4], "w")); json.dump(items, open(sys.argv[4] + ".items.json", "w"))
print(len(items), "items;", len(cfgs), "configs; typegain(s):", {k: round(v / 1000, 2) for k, v in tg.items()}, "base", round(base_ms / 1000, 2))
