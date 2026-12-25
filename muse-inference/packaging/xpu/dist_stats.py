#!/usr/bin/env python3
"""Compare the first-4-token text distribution of each arm with plain sampling from the same prefix (dist_test.sh output).
Reports per arm: chi-square homogeneity (rare outcomes merged to expected >= 5), total-variation distance with bootstrap 95% CI, the noise floor
(TV between the two independent plain arms, and the TV null from random splits of the pooled plain samples), a permutation p-value, and the
minimum TV detectable with 80% power at this sample size (simulated by moving mass from the most frequent outcomes into a new outcome).
usage: dist_stats.py <dir> <tag> <prefix chars (0 = whole 4-token text)> [arms...]
The joint of 4 tokens is too sparse for 2000 samples (thousands of outcomes), so outcomes are coarsened to the first K characters of the generated text."""
import collections, json, math, re, sys, numpy as np
D, TAG, KC = sys.argv[1], sys.argv[2], int(sys.argv[3]); ARMS = sys.argv[4:] or ["plain", "plain2", "delta", "rs"]; rng = np.random.default_rng(1)
def load(a): return [(json.loads(m[1])[:KC] if KC else m[1]) for m in (re.match(r'\[listtext \d+\] (".*")$', l.rstrip("\n")) for l in open(f"{D}/{TAG}_{a}.txt")) if m]
S = {a: load(a) for a in ARMS}; keys = sorted({x for v in S.values() for x in v}); idx = {k: i for i, k in enumerate(keys)}
def counts(v): c = np.zeros(len(keys)); [c.__setitem__(idx[x], c[idx[x]] + 1) for x in v]; return c
C = {a: counts(v) for a, v in S.items()}
def tv(a, b): return 0.5 * np.abs(a / a.sum() - b / b.sum()).sum()
def chi2(a, b):
    tot = a + b; keep = tot >= 10; extra = np.array([a[~keep].sum(), b[~keep].sum()]); A = np.append(a[keep], extra[0]); B = np.append(b[keep], extra[1]); m = (A + B) > 0; A, B = A[m], B[m]
    na, nb = A.sum(), B.sum(); pa = (A + B) / (na + nb); ea, eb = pa * na, pa * nb; st = ((A - ea) ** 2 / ea + (B - eb) ** 2 / eb).sum(); dof = len(A) - 1
    z = ((st / dof) ** (1 / 3) - (1 - 2 / (9 * dof))) / math.sqrt(2 / (9 * dof)); return st, dof, 0.5 * math.erfc(z / math.sqrt(2))
pool = S["plain"] + S["plain2"] if "plain2" in S else S["plain"]; pool = np.array([idx[x] for x in pool]); n = len(S["plain"])
null = []
for _ in range(2000): p = rng.permutation(pool); null.append(tv(np.bincount(p[:n], minlength=len(keys)).astype(float), np.bincount(p[n:2 * n], minlength=len(keys)).astype(float)))
null = np.array(null); print(f"{TAG}: {len(keys)} distinct outcomes, N per arm {[len(v) for v in S.values()]}; TV noise floor between two plain halves: mean {null.mean():.4f}, 95th pct {np.percentile(null, 95):.4f}")
res = {}
ref = C["plain"]  # every arm is compared with the first plain arm only; the permutation null comes from plain vs plain2 (same size)
for a in ARMS:
    if a == "plain": continue
    ref_a = ref; t = tv(C[a], ref_a); st, dof, p = chi2(C[a], ref_a)
    arr = np.array([idx[x] for x in S[a]]); bs = []
    for _ in range(1000):
        r = rng.choice(arr, len(arr)); bs.append(tv(np.bincount(r, minlength=len(keys)).astype(float), ref_a))
    pperm = float((null >= t).mean()); res[a] = dict(tv=float(t), tv_ci95=np.percentile(bs, [2.5, 97.5]).round(4).tolist(), chi2=float(st), dof=int(dof), p=float(p), p_perm=pperm)
    print(f"  {a:7s} TV vs plain {t:.4f} (null mean {null.mean():.4f}, null 95th pct {np.percentile(null,95):.4f}; plug-in bootstrap CI {res[a]['tv_ci95'][0]:.4f}-{res[a]['tv_ci95'][1]:.4f}, biased upward at this N)  chi2 {st:.1f}/{dof} p={p:.3f}  permutation p={pperm:.3f}")
# power: perturb the reference by moving mass delta from its most frequent outcome(s) into a never-seen outcome, N samples per arm
def power(delta, trials=300):
    p0 = ref / ref.sum(); order = np.argsort(-p0); p1 = np.append(p0, 0.0); take = delta
    for i in order:
        m = min(p1[i], take); p1[i] -= m; take -= m
        if take <= 1e-12: break
    p1[-1] += delta; hit = 0
    for _ in range(trials):
        a = rng.multinomial(n, p1 / p1.sum()); b = rng.multinomial(n, np.append(p0, 0.0)); aa, bb = a.astype(float), b.astype(float)
        if chi2(aa, bb)[2] < 0.05: hit += 1
    return hit / trials
lo = None
for d in (0.01, 0.015, 0.02, 0.03, 0.04, 0.06, 0.08):
    pw = power(d)
    if pw >= 0.8 and lo is None: lo = d
    print(f"  power at TV shift {d:.3f}: {pw:.2f}")
res["min_detectable_tv_80pct_power"] = lo; json.dump(res, open(f"{D}/{TAG}_k{KC}_stats.json", "w"), indent=1); print("  minimum detectable TV shift at 80% power (chi-square, alpha 0.05):", lo)
