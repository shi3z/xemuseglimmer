#!/usr/bin/env python3
"""Compare two LOGIT_DUMP files of a multi-request greedy run (MUSE_PROMPT_LIST, no speculation), request by request.

Each request contributes `steps` one-row records (the engine's own warm-up request, `warm` records, comes first). A request's rows are
compared up to its first greedy divergence (its context is identical until then): bitwise equality, top-1 agreement, KL, max |dlogit|.
usage: compare_requests.py a.bin b.bin [steps=24] [warm=8]
"""
import struct, sys
import numpy as np
def recs(p):
    out = []
    with open(p, "rb") as f:
        while True:
            h = f.read(12)
            if len(h) < 12: break
            k, rows, v = struct.unpack("<iii", h); f.read(12 * rows)
            out.append(np.frombuffer(f.read(4 * rows * v), np.float32).reshape(rows, v))
    return out
def lsm(x): x = x.astype(np.float64); x = x - x.max(); return x - np.log(np.exp(x).sum())
a, b = recs(sys.argv[1]), recs(sys.argv[2]); steps = int(sys.argv[3]) if len(sys.argv) > 3 else 24; warm = int(sys.argv[4]) if len(sys.argv) > 4 else 8
nreq = (len(a) - warm) // steps; tot = bit = t1 = 0; kls = []; mx = 0.0; first = []
for r in range(nreq):
    base = warm + r * steps
    for j in range(steps):
        x, y = a[base + j][0], b[base + j][0]
        tot += 1; bit += int((x == y).all()); t1 += int(x.argmax() == y.argmax())
        pa, pb = lsm(x), lsm(y); kls.append(float((np.exp(pa) * (pa - pb)).sum())); mx = max(mx, float(np.abs(x - y).max()))
        if x.argmax() != y.argmax(): first.append((r, j)); break   # contexts differ from the next row on
print(f"{sys.argv[1].split('/')[-1]} vs {sys.argv[2].split('/')[-1]}: {nreq} requests, {tot} context-identical rows, bitwise equal {bit}, top-1 agree {t1}, "
      f"KL mean {np.mean(kls):.2e} max {np.max(kls):.2e}, max|dlogit| {mx:.3f}, first divergences {first}")
