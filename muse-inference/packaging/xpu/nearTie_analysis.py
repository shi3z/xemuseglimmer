#!/usr/bin/env python3
"""Near-tie analysis of the plain-flat divergence (Round 10): for request REQ (1-based index in MUSE_PROMPT_LIST) compare the logit rows of 4 arms at the
first position where plain-flat and plain-ring pick different argmax tokens (identical context before it).
usage: nearTie_analysis.py REQ plain_flat.bin plain_ring.bin dflash_flat.bin dflash_ring.bin"""
import struct, sys, numpy as np
def load(path, req):
    out = []
    with open(path, "rb") as f:
        while True:
            h = f.read(12)
            if len(h) < 12: break
            kd, rows, vocab = struct.unpack("<iii", h); meta = [struct.unpack("<qi", f.read(12)) for _ in range(rows)]
            lg = np.frombuffer(f.read(4 * rows * vocab), dtype=np.float32).reshape(rows, vocab)
            if (kd >> 8) == req: out.append((kd & 255, [m[0] for m in meta], [m[1] for m in meta], lg))
    return out
req = int(sys.argv[1]); names = ["plain-flat", "plain-ring", "dflash-flat", "dflash-ring"]; R = [load(p, req) for p in sys.argv[2:6]]
def plain_rows(recs): return {p: row for k, ps, _, lg in recs if k == 0 for p, row in zip(ps, lg)}
PF, PR = plain_rows(R[0]), plain_rows(R[1]); print("rows (req %d): plain-flat %d, plain-ring %d" % (req, len(PF), len(PR)))
common = sorted(set(PF) & set(PR)); ps = None
for p in common:
    if int(np.argmax(PF[p])) != int(np.argmax(PR[p])): ps = p; break
if ps is None: print("no argmax divergence between plain-flat and plain-ring in this request"); sys.exit(0)
print("first divergence: input position %d (predicts %d); steps before it in common: %d" % (ps, ps + 1, sum(1 for q in common if q < ps)))
# error of the whole teacher-forced prefix before the divergence: max |logit diff| and KL on identical contexts
def lsm(x): x = x.astype(np.float64); m = x.max(); return x - m - np.log(np.exp(x - m).sum())
kl = []; mad = []
for p in common:
    if p >= ps: break
    a, b = lsm(PF[p]), lsm(PR[p]); kl.append(float((np.exp(a) * (a - b)).sum())); mad.append(float(np.abs(PF[p] - PR[p]).max()))
print("before divergence (identical contexts, %d rows): flat-vs-ring KL mean %.2e max %.2e, max|dlogit| mean %.4f max %.4f" % (len(kl), np.mean(kl), np.max(kl), np.mean(mad), np.max(mad)))
rows = {"plain-flat": [PF[ps]], "plain-ring": [PR[ps]], "dflash-flat": [], "dflash-ring": []}
for nm, recs in (("dflash-flat", R[2]), ("dflash-ring", R[3])):
    for k, pos, tok, lg in recs:
        for p, row in zip(pos, lg):
            if p == ps: rows[nm].append(row)
for nm in names:
    for i, row in enumerate(rows[nm]):
        o = np.argsort(-row)[:4]; print("%-12s cand%d top4 ids %s logits %s  margin top1-top2 %.4f" % (nm, i, o.tolist(), [round(float(row[j]), 4) for j in o], float(row[o[0]] - row[o[1]])))
a, b = PF[ps], PR[ps]; o = np.argsort(-a)[:2]
print("flat-vs-ring at the divergence row: |dlogit| on the two contested tokens: %s ; max|dlogit| over vocab %.4f" % ([round(float(abs(a[j] - b[j])), 4) for j in o], float(np.abs(a - b).max())))
print("typical flat-vs-ring |dlogit| before divergence (mean of per-row max): %.4f" % np.mean(mad))
