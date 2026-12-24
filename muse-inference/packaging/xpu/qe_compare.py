#!/usr/bin/env python3
"""Compare two LOGIT_DUMP files of the same MUSE_PROMPT_LIST run (greedy). The first 8 records are the engine warm-up request, then 16 records per request.
Row 0 of a request is the logit row right after the prefill, the others are decode steps; rows are compared while the greedy contexts are identical (up to and including the first
argmax disagreement). The record kind carries the request index (executorch patch 0011). usage: qe_compare.py base.bin variant.bin [labels comma-separated, one per request after warm-up] -> prints one JSON line"""
import struct, sys, json
import numpy as np
def load(p):
    """Requests of a MUSE_PROMPT_LIST run: the record kind carries the request index in bits 8.. (executorch patch 0011); request 0 = warm-up + the main prompt, dropped."""
    reqs = {}
    with open(p, 'rb') as f:
        while True:
            h = f.read(12)
            if len(h) < 12: break
            k, n, v = struct.unpack('<iii', h); f.read(12 * n); row = np.frombuffer(f.read(4 * n * v), np.float32).reshape(n, v)[0].copy()
            if k >> 8: reqs.setdefault(k >> 8, []).append(row)
    return [reqs[i] for i in sorted(reqs)]
def lsm(x): x = x.astype(np.float64); x -= x.max(); return x - np.log(np.exp(x).sum())
a, b = load(sys.argv[1]), load(sys.argv[2]); labels = sys.argv[3].split(',') if len(sys.argv) > 3 else [str(i) for i in range(len(a))]
per = []; allkl = []; t1 = 0; tot = 0; t5 = 0; first_div = []
for i, (ra, rb) in enumerate(zip(a, b)):
    kls = []; agree = 0; n = 0
    for j, (x, y) in enumerate(zip(ra, rb)):
        pa, pb = lsm(x), lsm(y); kl = float((np.exp(pa) * (pa - pb)).sum()); kls.append(kl); n += 1
        ok = int(x.argmax() == y.argmax()); agree += ok; t5 += int(y.argmax() in np.argsort(-x)[:5])
        if not ok: first_div.append((labels[i] if i < len(labels) else i, j)); break
    per.append(dict(req=labels[i] if i < len(labels) else i, rows=n, top1=agree / max(n, 1), kl_row0=kls[0], kl_mean=float(np.mean(kls))))
    allkl += kls; t1 += agree; tot += n
cat = {}
for p in per: c = ''.join(ch for ch in str(p['req']) if not ch.isdigit()); cat.setdefault(c, []).append(p)
res = dict(requests=len(per), rows=tot, top1=t1 / tot, top5_of_base=t5 / tot, kl_mean=float(np.mean(allkl)), kl_row0_mean=float(np.mean([p['kl_row0'] for p in per])), kl_max=float(np.max(allkl)),
           row0_top1=float(np.mean([a_[0].argmax() == b_[0].argmax() for a_, b_ in zip(a, b)])), first_divergences=first_div,
           by_category={c: dict(kl_mean=float(np.mean([p['kl_mean'] for p in v])), kl_row0=float(np.mean([p['kl_row0'] for p in v])), top1=float(np.mean([p['top1'] for p in v]))) for c, v in cat.items()})
print(json.dumps(res))
