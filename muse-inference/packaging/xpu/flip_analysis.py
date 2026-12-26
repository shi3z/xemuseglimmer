#!/usr/bin/env python3
"""Attribute top-1 disagreements between two LOGIT_DUMP files: print, for every first-disagreement row, the top-2 logits (token ids) of both arms and the margin. A near-tie (margin of the reference
within the arms' typical logit noise) is FP16 rounding; a large margin would be a KV bug. usage: flip_analysis.py a.bin b.bin"""
import sys, numpy as np
sys.argv, args = sys.argv[:1], sys.argv[1:]
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import struct
def load(path):
    R = {}
    with open(path, "rb") as f:
        while True:
            h = f.read(12)
            if len(h) < 12: break
            kind, rows, vocab = struct.unpack("<iii", h); meta = [struct.unpack("<qi", f.read(12)) for _ in range(rows)]; lg = np.frombuffer(f.read(4 * rows * vocab), dtype=np.float32).reshape(rows, vocab)
            if kind & 0xFF == 0:
                for (p, t), row in zip(meta, lg): R.setdefault(kind >> 8, {})[p] = row.copy()
    return R
A, B = load(args[0]), load(args[1]); noise = []
for idx in sorted(set(A) & set(B)):
    for p in sorted(set(A[idx]) & set(B[idx])):
        a, b = A[idx][p], B[idx][p]
        if int(a.argmax()) == int(b.argmax()): noise.append(float(np.abs(a - b).max())); continue
        ta, tb = np.argsort(-a)[:2], np.argsort(-b)[:2]
        print(f"prompt {idx} pos {p}: A top2 ids {ta.tolist()} logits {a[ta].round(3).tolist()} margin {a[ta[0]] - a[ta[1]]:.4f} | B top2 ids {tb.tolist()} logits {b[tb].round(3).tolist()} margin {b[tb[0]] - b[tb[1]]:.4f} | A logit of B's choice {a[tb[0]]:.3f} B logit of A's choice {b[ta[0]]:.3f}")
        break
print("max |logit diff| over agreeing rows: median %.3f p95 %.3f max %.3f (n=%d)" % (np.median(noise), np.percentile(noise, 95), max(noise), len(noise)))
