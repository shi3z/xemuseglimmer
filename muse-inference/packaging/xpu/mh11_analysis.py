#!/usr/bin/env python3
"""Round 11 Phase 1/2 analysis of ma_hard.py eval rows (jsonl, several seeds, 13 methods).
usage: mh11_analysis.py out.md rows1.jsonl [rows2.jsonl ...]
Unit of analysis = problem (cluster): accuracy of a method on a problem is the mean over seeds. Confidence intervals: cluster bootstrap over problems (10,000 resamples).
Paired comparison vs `single` and vs the matched-token baseline: bootstrap of the per-problem difference; p from the bootstrap sign distribution; Holm correction over all method-vs-reference tests.
Mechanism metrics per method: initial accuracy (first_correct), final accuracy, wrong->right / right->wrong rates, oracle pass@N (any initial candidate correct), candidate wrongness correlation (excess of 'all candidates wrong' over independence), hypothesis diversity (distinct behaviour signatures / candidates)."""
import json, sys, collections, math, random
import numpy as np
out = sys.argv[1]; rows = [json.loads(l) for f in sys.argv[2:] for l in open(f) if l.strip()]
rows = [r for r in rows if r.get("split") == "final"]
M = sorted({r["method"] for r in rows}); P = sorted({(r["cat"], r["d"], r["i"]) for r in rows}); pid = {p: k for k, p in enumerate(P)}
def mat(field, meth):
    a = np.full((len(P), 1), np.nan); acc = collections.defaultdict(list)
    for r in rows:
        if r["method"] == meth: acc[pid[(r["cat"], r["d"], r["i"])]].append(field(r))
    v = np.full(len(P), np.nan)
    for k, x in acc.items(): v[k] = np.mean(x)
    return v
rng = np.random.default_rng(1); B = 10000
def ci(v):
    v = v[~np.isnan(v)]; bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(B)]; return v.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), len(v)
def paired(a, b):
    m = ~np.isnan(a) & ~np.isnan(b); d = (a - b)[m]
    if len(d) == 0: return float("nan"), float("nan"), float("nan"), float("nan")
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)]); p = 2 * min((bs <= 0).mean(), (bs >= 0).mean()); return d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), max(p, 1.0 / B)
def holm(ps):
    o = sorted(range(len(ps)), key=lambda i: ps[i]); adj = [0] * len(ps); run = 0
    for rank, i in enumerate(o): run = max(run, min(1.0, (len(ps) - rank) * ps[i])); adj[i] = run
    return adj
acc = {m: mat(lambda r: float(r["correct"]), m) for m in M}; tok = {m: mat(lambda r: r["tokens"], m) for m in M}; ptk = {m: mat(lambda r: r["ptokens"], m) for m in M}
wall = {m: mat(lambda r: r["wall_s"], m) for m in M}; first = {m: mat(lambda r: float(r["first_correct"]), m) for m in M}
L = ["# Round 11 Phase 1/2: multi-agent intelligence on %d problems x %s seeds\n" % (len(P), sorted({r["seed"] for r in rows})), "Problem-level clusters, cluster bootstrap 95% CI (10k), paired difference vs `single`, Holm-adjusted p over the method-vs-single tests. GPU-work proxy = prefill tokens x0.1 + generated tokens (an ESTIMATE, not measured GPU time). wall_s is measured under PAR-way problem concurrency (see `par` field) and is NOT an isolated latency.\n",
     "| method | n | accuracy [95% CI] | paired vs single (diff [CI]) | p (raw) | p (Holm) | gen tokens/problem | prefill tok | GPU-work proxy |", "|---|---|---|---|---|---|---|---|---|"]
ref = "single"; tests = [m for m in M if m != ref and ref in acc]; pr = {}
for m in tests: pr[m] = paired(acc[m], acc[ref])
adj = dict(zip(tests, holm([pr[m][3] for m in tests])))
for m in sorted(M, key=lambda m: -np.nanmean(acc[m])):
    a, lo, hi, n = ci(acc[m]); t = np.nanmean(tok[m]); pt = np.nanmean(ptk[m])
    d = ("%+.3f [%+.3f, %+.3f]" % pr[m][:3], "%.4f" % pr[m][3], "%.4f" % adj[m]) if m in pr else ("-", "-", "-")
    L.append("| %s | %d | %.3f [%.3f, %.3f] | %s | %s | %s | %.0f | %.0f | %.0f |" % (m, n, a, lo, hi, d[0], d[1], d[2], t, pt, t + 0.1 * pt))
L += ["", "## Equal-token comparison against single-agent baselines", "Each collaborative method is compared with the single-agent baseline whose mean generated tokens is closest (`single` = medium effort 1,800 cap; `extended` = high effort, 5,000 cap; `extended_hi` = xhigh effort, 9,000 cap; `repeat` = sequential retries). A collaborative gain is attributable to collaboration only if it exceeds the gain of the token-matched baseline.", "", "| method | tokens | accuracy | closest single-agent baseline | its tokens | its accuracy | paired diff vs baseline [CI] | p (Holm) |", "|---|---|---|---|---|---|---|---|"]
base = [m for m in ("single", "extended", "extended_hi", "repeat") if m in acc]; collab = [m for m in M if m not in ("single", "extended", "extended_hi")]
ps2 = []; cmp_ = []
for m in collab:
    b = min(base, key=lambda x: abs(np.nanmean(tok[x]) - np.nanmean(tok[m]))) if base else None
    if b and b != m: ps2.append(paired(acc[m], acc[b])); cmp_.append((m, b))
adj2 = holm([x[3] for x in ps2]) if ps2 else []
for (m, b), pp, aj in zip(cmp_, ps2, adj2): L.append("| %s | %.0f | %.3f | %s | %.0f | %.3f | %+.3f [%+.3f, %+.3f] | %.4f |" % (m, np.nanmean(tok[m]), np.nanmean(acc[m]), b, np.nanmean(tok[b]), np.nanmean(acc[b]), pp[0], pp[1], pp[2], aj))
L += ["", "## Mechanism metrics (Phase 2)", "initial = accuracy of the first attempt; final = after collaboration; w2r / r2w = fraction of problems whose first attempt was wrong / right and whose final answer is right / wrong; pass@N = oracle: any initial candidate correct; allwrong-excess = P(all candidates wrong) / independent expectation (1-p)^N (>1 = errors are correlated); diversity = distinct behaviour signatures / candidates.", "", "| method | initial | final | w2r | r2w | pass@N (oracle) | N cand | allwrong-excess | diversity |", "|---|---|---|---|---|---|---|---|---|"]
for m in M:
    rs = [r for r in rows if r["method"] == m]; f1 = np.array([r["first_correct"] for r in rs], float); f2 = np.array([r["correct"] for r in rs], float)
    w2r = ((f1 == 0) & (f2 == 1)).sum() / max(1, (f1 == 0).sum()); r2w = ((f1 == 1) & (f2 == 0)).sum() / max(1, (f1 == 1).sum())
    cs = [r for r in rs if r.get("cand_correct")]
    if cs:
        n = np.mean([len(r["cand_correct"]) for r in cs]); p = np.mean([np.mean(r["cand_correct"]) for r in cs]); pat = np.mean([any(r["cand_correct"]) for r in cs]); aw = np.mean([not any(r["cand_correct"]) for r in cs]); ind = (1 - p) ** n
        div = np.mean([len(set(r["cand_sig"])) / max(1, len(r["cand_sig"])) for r in cs]); L.append("| %s | %.3f | %.3f | %.3f | %.3f | %.3f | %.1f | %.2f | %.2f |" % (m, f1.mean(), f2.mean(), w2r, r2w, pat, n, aw / ind if ind > 0 else float("nan"), div))
    else: L.append("| %s | %.3f | %.3f | %.3f | %.3f | - | 1 | - | - |" % (m, f1.mean(), f2.mean(), w2r, r2w))
L += ["", "## By category (accuracy)", "| method | " + " | ".join(sorted({p[0] for p in P})) + " |", "|---|" + "---|" * len({p[0] for p in P})]
for m in M: L.append("| %s | " % m + " | ".join("%.2f" % np.nanmean([acc[m][pid[p]] for p in P if p[0] == c]) for c in sorted({p[0] for p in P})) + " |")
open(out, "w").write("\n".join(L) + "\n"); print("\n".join(L[:30]))
