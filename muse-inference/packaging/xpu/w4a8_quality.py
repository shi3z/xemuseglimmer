#!/usr/bin/env python3
"""Compare two LOGIT_DUMP files (reference = FP16/Q4_K path, test = W4A8) request by request, teacher-forced: rows are compared while the
generated token prefix of both runs is identical. Reports mean/p95/p99/max KL(ref||test), top-1 agreement, logit error. usage: w4a8_quality.py ref.bin test.bin [json out]"""
import json, struct, sys, numpy as np
def load(path):
    R = {}
    with open(path, "rb") as f:
        while True:
            h = f.read(12)
            if len(h) < 12: break
            kind, rows, vocab = struct.unpack("<iii", h)
            meta = [struct.unpack("<qi", f.read(12)) for _ in range(rows)]
            lg = np.frombuffer(f.read(4 * rows * vocab), dtype=np.float32).reshape(rows, vocab)
            if kind & 0xFF == 0:
                for (p, t), row in zip(meta, lg): R.setdefault(kind >> 8, {})[p] = row.copy()
    return R
def lsm(x): x = x.astype(np.float64); m = x.max(); return x - m - np.log(np.exp(x - m).sum())
A, B = load(sys.argv[1]), load(sys.argv[2]); kl, top1, mae, lmax, first, rmse = [], [], [], [], [], []
for idx in sorted(set(A) & set(B)):
    for p in sorted(set(A[idx]) & set(B[idx])):
        a, b = A[idx][p], B[idx][p]; la, lb = lsm(a), lsm(b); k = float((np.exp(la) * (la - lb)).sum())
        kl.append(k); t = int(a.argmax()) == int(b.argmax()); top1.append(t); mae.append(float(np.abs(a - b).mean())); rmse.append(float(np.sqrt(((a.astype(np.float64) - b) ** 2).mean()))); lmax.append(float(np.abs(a - b).max())); first.append(p == min(A[idx]))
        if not t: break  # contexts diverge after the first disagreeing greedy token
kl = np.array(kl); first = np.array(first); top1 = np.array(top1)
r = dict(rows=len(kl), prompts=len(set(A) & set(B)), kl_mean=float(kl.mean()), kl_p50=float(np.percentile(kl, 50)), kl_p95=float(np.percentile(kl, 95)), kl_p99=float(np.percentile(kl, 99)), kl_max=float(kl.max()),
         top1=float(top1.mean()), logit_mae_mean=float(np.mean(mae)), logit_rmse_mean=float(np.mean(rmse)), logit_rmse_max=float(np.max(rmse)), logit_absmax_mean=float(np.mean(lmax)), logit_absmax_max=float(np.max(lmax)),
         first_row_kl_mean=float(kl[first].mean()) if first.any() else None, first_row_top1=float(top1[first].mean()) if first.any() else None)
print(json.dumps(r, indent=1))
if len(sys.argv) > 3: json.dump(r, open(sys.argv[3], "w"), indent=1)
