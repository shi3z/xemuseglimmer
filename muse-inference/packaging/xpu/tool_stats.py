#!/usr/bin/env python3
"""Score tool_test.sh outputs: success = first JSON object in the reply parses, names the expected tool, and carries every required argument as a non-empty string.
Reports the success rate per arm with a Wilson 95% interval and the bootstrap interval of the difference to plain. usage: tool_stats.py <out dir> <spec.json> [repeats]"""
import json, re, sys, numpy as np
D, SPEC = sys.argv[1:3]; spec = json.load(open(SPEC)); rng = np.random.default_rng(0)
def ok(text, s):
    t = json.loads(text) if text.startswith('"') else text
    i = t.find("{")
    if i < 0: return False
    try: obj, _ = json.JSONDecoder().raw_decode(t[i:])
    except Exception: return False
    a = obj.get("args", {}) if isinstance(obj, dict) else {}
    return isinstance(obj, dict) and obj.get("tool") == s["tool"] and isinstance(a, dict) and all(isinstance(a.get(k), str) and a.get(k) for k in s["required"])
def wilson(k, n, z=1.96): p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); r = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)); return round((c - r) / d, 3), round((c + r) / d, 3)
R = {}
for arm in ("plain", "delta", "rs"):
    try: lines = [json.loads(re.match(r'\[listtext (\d+)\] (".*")$', l.rstrip("\n"))[2]) for l in open(f"{D}/tool_{arm}.txt")]
    except FileNotFoundError: continue
    # request k (1-based list index) <-> prompt (k mod 12): the first request (index 0) is p0 and is not printed
    R[arm] = np.array([ok(t, spec[(k + 1) % 12]) for k, t in enumerate(lines)])
for arm, v in R.items(): print(f"{arm:6s} success {v.sum()}/{len(v)} = {v.mean():.3f}  Wilson95 {wilson(int(v.sum()), len(v))}")
if "plain" in R:
    for arm in ("delta", "rs"):
        if arm in R:
            d = [rng.choice(R[arm], len(R[arm])).mean() - rng.choice(R["plain"], len(R["plain"])).mean() for _ in range(4000)]
            print(f"  {arm} - plain: {R[arm].mean() - R['plain'].mean():+.3f}  bootstrap95 {np.percentile(d, [2.5, 97.5]).round(3).tolist()}")
