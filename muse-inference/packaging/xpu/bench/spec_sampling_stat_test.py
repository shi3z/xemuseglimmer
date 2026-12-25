#!/usr/bin/env python3
"""Statistical exactness test of the DFlash2 block rejection sampler on tiny artificial distributions.

Mirrors speculative_executor.cpp: the draft draws a chain d1..dn where d_l ~ q_l(.|d_{l-1}) (Markov, like the selector's pairwise term;
q has restricted support, like the top-K candidate list); the verifier accepts d_l w.p. min(1, p_l(d_l)/q_l(d_l)) with p_l = target
conditional given the committed prefix, rejects -> draws from max(p-q,0)/Z, and if all n are accepted draws a bonus token from p_{n+1}.
Claim: the emitted token stream is distributed exactly as plain sampling from p. We compare the joint law of the first L emitted tokens
(chi-square vs the exact joint) and also run a delta (greedy) draft and a *wrong-support* q to show the test has power.
usage: spec_sampling_stat_test.py [samples=400000] [seed=0]"""
import sys, itertools, numpy as np
N = int(sys.argv[1]) if len(sys.argv) > 1 else 400000; rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
V, NDRAFT, L = 5, 3, 3
def softmax(x): e = np.exp(x - x.max()); return e / e.sum()
# target conditional p(. | prefix) : a fixed random function of the last two tokens (position-dependent)
TP = rng.normal(size=(L + NDRAFT + 2, V, V, V)) * 1.5
def p_target(pos, prefix):
    a = prefix[-1] if len(prefix) > 0 else 0; b = prefix[-2] if len(prefix) > 1 else 0
    return softmax(TP[pos, b, a])
# draft: q_l(. | previous draft token), support restricted to 3 of the 5 tokens (like top-K candidates), unrelated to p on purpose
QS = rng.normal(size=(NDRAFT, V, V)) * 1.5
SUP = [rng.choice(V, 3, replace=False) for _ in range(NDRAFT)]
def q_draft(l, prev, sharp=1.0):
    z = np.full(V, -1e9); z[SUP[l]] = QS[l, prev, SUP[l]] * sharp; return softmax(z)
def exact_joint():
    j = {}
    for t in itertools.product(range(V), repeat=L):
        pr = 1.0
        for i in range(L): pr *= p_target(i, list(t[:i]))[t[i]]
        j[t] = pr
    return j
def spec_stream(kind):
    out = []; anchor = 0
    while len(out) < L:
        pos = len(out); prefix = list(out)
        ds, qs, prev = [], [], anchor
        for l in range(NDRAFT):
            if kind == "delta": q = np.zeros(V); q[int(np.argmax(p_target(pos + l, prefix + ds)))] = 1.0   # greedy delta draft
            else: q = q_draft(l, prev, 1.0)
            d = int(rng.choice(V, p=q)); ds.append(d); qs.append(q); prev = d
        acc = 0
        for l, d in enumerate(ds):
            p = p_target(pos + l, prefix + ds[:l]); q = qs[l]
            if kind == "wrong": q = q * 0 + 1.0 / V                      # claim uniform q but draw from q_draft -> must FAIL the test
            if rng.random() * q[d] < p[d]: out.append(d); acc += 1
            else:
                r = np.maximum(p - q, 0); r = r / r.sum() if r.sum() > 0 else p
                out.append(int(rng.choice(V, p=r))); break
        else: out.append(int(rng.choice(V, p=p_target(pos + NDRAFT, prefix + ds))))
        if len(out) >= L: break
    return tuple(out[:L])
def plain_stream():
    out = []
    for i in range(L): out.append(int(rng.choice(V, p=p_target(i, out))))
    return tuple(out)
J = exact_joint(); keys = list(J); exp = np.array([J[k] for k in keys])
def chi2(counts):
    e = exp * counts.sum(); m = e > 5; stat = ((counts[m] - e[m]) ** 2 / e[m]).sum(); dof = m.sum() - 1
    # one-sided p-value via Wilson-Hilferty
    z = ((stat / dof) ** (1 / 3) - (1 - 2 / (9 * dof))) / np.sqrt(2 / (9 * dof)); import math
    return stat, dof, 0.5 * math.erfc(z / math.sqrt(2))
res = {}
for name, fn in (("plain", plain_stream), ("spec-sampled-q", lambda: spec_stream("q")), ("spec-greedy-delta", lambda: spec_stream("delta")), ("NEGATIVE: wrong q", lambda: spec_stream("wrong"))):
    c = np.zeros(len(keys)); idx = {k: i for i, k in enumerate(keys)}
    for _ in range(N): c[idx[fn()]] += 1
    s, d, pv = chi2(c); res[name] = (s, d, pv); print(f"{name:22s} chi2={s:9.1f} dof={d} p={pv:.4f}", "PASS" if pv > 0.001 else "FAIL", flush=True)
ok = all(res[k][2] > 0.001 for k in ("plain", "spec-sampled-q", "spec-greedy-delta")) and res["NEGATIVE: wrong q"][2] < 0.001
print("RESULT:", "OK (exact samplers pass, wrong-q negative control fails)" if ok else "UNEXPECTED"); sys.exit(0 if ok else 1)
