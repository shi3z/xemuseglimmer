#!/usr/bin/env python3
"""Re-quantisation of a (dequantised Q4_K) weight matrix to 4 bit with per-row or per-group scale + zero point, DPAS-order repacking, and error metrics.
The source weights are the model's own Q4_K weights dequantised (no higher precision copy of Muse Glimmer 1.5 is available here),
so every error below is measured against the *current* model and includes the double-quantisation step.
"""
import numpy as np
def quant(w, group, sym):
    """w (M,K) fp32 -> u (M,K) uint8 0..15, s (M,ng) f32, z (M,ng) int (0..15). group = values per scale (K for per-row)."""
    M, K = w.shape; ng = K // group; g = w.reshape(M, ng, group)
    if sym:
        s = np.abs(g).max(-1) / 7.0; s[s == 0] = 1.0; z = np.full((M, ng), 8, np.int32)
        u = np.clip(np.rint(g / s[..., None]), -7, 7) + 8
    else:
        lo = g.min(-1); hi = g.max(-1); s = (hi - lo) / 15.0; s[s == 0] = 1.0
        z = np.clip(np.rint(-lo / s), 0, 15).astype(np.int32); u = np.clip(np.rint(g / s[..., None]) + z[..., None], 0, 15)
    return u.reshape(M, K).astype(np.uint8), s.astype(np.float32), z
def dequant(u, s, z, group):
    M, K = u.shape; return ((u.reshape(M, K // group, group).astype(np.float32) - z[..., None]) * s[..., None]).reshape(M, K)
def write(prefix, u, s, z, group):
    """nibbles in DPAS B order [tile][blk][chunk][k/4][row][4 bytes]; scales/zeros [tile][group][16 rows]."""
    M, K = u.shape; T = M // 16; bpr = K // 256
    a = u.reshape(T, 16, bpr, 4, 2, 32); b = (a[:, :, :, :, 0, :] | (a[:, :, :, :, 1, :] << 4)).astype(np.uint8)   # (T,n,blk,c,l)
    b = b.reshape(T, 16, bpr, 4, 8, 4).transpose(0, 2, 3, 4, 1, 5)                                                # (T,blk,c,kk,n,4)
    np.ascontiguousarray(b).tofile(prefix + ".w4")
    ng = s.shape[1]; np.ascontiguousarray(s.reshape(T, 16, ng).transpose(0, 2, 1)).astype(np.float32).tofile(prefix + ".s")
    np.ascontiguousarray(z.reshape(T, 16, ng).transpose(0, 2, 1)).astype(np.uint8).tofile(prefix + ".z")
def metrics(y, ref):
    d = (y - ref).astype(np.float64); r = ref.astype(np.float64)
    cs = (y.astype(np.float64) * r).sum(1) / (np.linalg.norm(y.astype(np.float64), axis=1) * np.linalg.norm(r, axis=1) + 1e-30)
    return dict(rmse=float(np.sqrt((d ** 2).mean())), rel_rmse=float(np.sqrt((d ** 2).sum() / (r ** 2).sum())), cos_min=float(cs.min()), cos_mean=float(cs.mean()),
                max_abs=float(np.abs(d).max()), p999_abs=float(np.quantile(np.abs(d), 0.999)))
