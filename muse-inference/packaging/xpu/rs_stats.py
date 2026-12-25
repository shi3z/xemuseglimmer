#!/usr/bin/env python3
"""Multi-seed statistics of rs_sweep.sh output: per class and mode median / IQR / bootstrap 95% CI of tok/s, accepted tokens per verification,
acceptance rate, and the paired ratio probabilistic/delta (per-prompt medians, bootstrap over runs). usage: rs_stats.py <rs_sweep out> <out json>"""
import collections, json, sys, numpy as np
rng = np.random.default_rng(0); R = collections.defaultdict(list)
for l in open(sys.argv[1]):
    f = l.split()
    if len(f) < 12: continue
    tag, nd, mode, rep, tps, tok, pr, ac, ve, fw, prop, acm = f[:12]
    if int(ve) == 0 or int(pr) == 0: continue
    R[(tag, mode)].append(dict(tps=float(tps), tpv=int(tok) / int(ve), acc=int(ac) / int(pr), fw=float(fw), prop=float(prop), acm=float(acm)))
cls = lambda t: t.rstrip("0123456789"); boot = lambda x, fn=np.median: np.percentile([fn(rng.choice(x, len(x))) for _ in range(4000)], [2.5, 97.5]).round(2).tolist()
out = {}
for c in ("code", "json", "math", "prose"):
    o = {}
    for mode in ("delta", "rs@1.0"):
        runs = [r for (t, m), v in R.items() if cls(t) == c and m == mode for r in v]
        if not runs: continue
        tps = np.array([r["tps"] for r in runs]); o[mode] = dict(n=len(runs), median_tps=float(np.median(tps)), q25=float(np.percentile(tps, 25)), q75=float(np.percentile(tps, 75)), ci95=boot(tps),
            tok_per_verify=float(np.mean([r["tpv"] for r in runs])), accept_rate=float(np.mean([r["acc"] for r in runs])), verify_ms=float(np.mean([r["fw"] for r in runs])), propose_ms=float(np.mean([r["prop"] for r in runs])), accept_commit_ms=float(np.mean([r["acm"] for r in runs])))
    # paired per-prompt ratio of medians, bootstrapped over prompts and runs
    tags = sorted({t for (t, m) in R if cls(t) == c}); ratios = []
    for _ in range(4000):
        rs = []
        for t in tags:
            a = np.array([r["tps"] for r in R[(t, "delta")]]); b = np.array([r["tps"] for r in R[(t, "rs@1.0")]])
            rs.append(np.median(rng.choice(b, len(b))) / np.median(rng.choice(a, len(a))))
        ratios.append(float(np.exp(np.mean(np.log(rs)))))
    o["speedup_geomean"] = float(np.exp(np.mean([np.log(np.median([r["tps"] for r in R[(t, "rs@1.0")]]) / np.median([r["tps"] for r in R[(t, "delta")]])) for t in tags])))
    o["speedup_ci95"] = np.percentile(ratios, [2.5, 97.5]).round(3).tolist(); o["prompts"] = tags; out[c] = o
    d, p = o["delta"], o["rs@1.0"]
    print(f"{c:5s} delta {d['median_tps']:6.1f} [{d['ci95'][0]:.1f},{d['ci95'][1]:.1f}] tok/s  acc {d['accept_rate']:.2f} tok/ver {d['tok_per_verify']:.2f} | prob {p['median_tps']:6.1f} [{p['ci95'][0]:.1f},{p['ci95'][1]:.1f}] acc {p['accept_rate']:.2f} tok/ver {p['tok_per_verify']:.2f} | speedup x{o['speedup_geomean']:.2f} CI{o['speedup_ci95']}  (verify {p['verify_ms']:.0f} ms, propose {p['propose_ms']:.1f} ms, accept+commit {p['accept_commit_ms']:.2f} ms)")
json.dump(out, open(sys.argv[2], "w"), indent=1)
# pooled over all prompts: geometric-mean speedup and tokens-per-verify ratio with bootstrap CI (resampling runs inside each prompt)
tags = sorted({t for (t, m) in R}); sp, tv = [], []
for _ in range(4000):
    a1, a2 = [], []
    for t in tags:
        d = R[(t, "delta")]; p = R[(t, "rs@1.0")]; di = rng.integers(0, len(d), len(d)); pi = rng.integers(0, len(p), len(p))
        a1.append(np.median([p[i]["tps"] for i in pi]) / np.median([d[i]["tps"] for i in di])); a2.append(np.mean([p[i]["tpv"] for i in pi]) / np.mean([d[i]["tpv"] for i in di]))
    sp.append(np.exp(np.mean(np.log(a1)))); tv.append(np.exp(np.mean(np.log(a2))))
out["pooled"] = dict(prompts=len(tags), speedup=float(np.mean(sp)), speedup_ci95=np.percentile(sp, [2.5, 97.5]).round(3).tolist(), tok_per_verify_ratio=float(np.mean(tv)), tok_per_verify_ci95=np.percentile(tv, [2.5, 97.5]).round(3).tolist())
print("POOLED", out["pooled"]); json.dump(out, open(sys.argv[2], "w"), indent=1)
