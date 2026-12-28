"""Quantisers for a KV tensor X [S, C] (S tokens, C channels) with layouts token/channel/mixed and group size G.
Every method returns (decoded X [S,C], bits_per_value including FP16 side data)."""
import torch
from bc5 import encode_decode

def to_groups(X, layout, G):
    S, C = X.shape
    if layout == "token":      # G consecutive tokens, fixed channel; blocks of 16 consecutive tokens
        return X.t().reshape(C, S // G, G).reshape(-1, G), ("token", S, C, G)
    if layout == "channel":    # G consecutive channels, fixed token
        return X.reshape(S, C // G, G).reshape(-1, G), ("channel", S, C, G)
    if layout == "mixed":      # 4x4 (token x channel) texel tiles = BC5-native; group = G/16 tiles along channels
        nb = G // 16
        t = X.reshape(S // 4, 4, C // 4, 4).permute(0, 2, 1, 3).reshape(S // 4, C // 4, 16)   # tile = [tok4][ch4]
        return t.reshape(S // 4, C // (4 * nb), nb * 16).reshape(-1, G), ("mixed", S, C, G)
    raise ValueError(layout)

def from_groups(Y, meta):
    layout, S, C, G = meta
    if layout == "token":   return Y.reshape(C, S // G, G).reshape(C, S).t().contiguous()
    if layout == "channel": return Y.reshape(S, C // G, G).reshape(S, C)
    nb = G // 16
    t = Y.reshape(S // 4, C // (4 * nb), nb * 16).reshape(S // 4, C // 4, 4, 4)   # [S/4, C/4, tok, ch]
    return t.permute(0, 2, 1, 3).reshape(S, C)

def _bc5(g, snorm, mode):
    """g [N,G] groups; blocks = consecutive 16 inside the group. mode: raw (per-tensor affine) / scale (per-group FP16)."""
    N, G = g.shape
    if mode == "raw":
        if snorm: sc = g.abs().max().clamp(min=1e-8); u = g / sc
        else: lo, hi = g.min(), g.max(); u = (g - lo) / (hi - lo).clamp(min=1e-8)
        dec, *_ = encode_decode(u.reshape(-1, 16), snorm)
        dec = dec.reshape(N, G)
        out = dec * sc if snorm else dec * (hi - lo) + lo
        return out, 4.0
    if snorm:
        sc = g.abs().amax(-1, keepdim=True).clamp(min=1e-8).half().float()
        dec, *_ = encode_decode((g / sc).clamp(-1, 1).reshape(-1, 16), True)
        return dec.reshape(N, G) * sc, 4.0 + 16.0 / G
    lo = g.amin(-1, keepdim=True).half().float(); hi = g.amax(-1, keepdim=True).half().float()
    sc = (hi - lo).clamp(min=1e-8).half().float()
    dec, *_ = encode_decode(((g - lo) / sc).clamp(0, 1).reshape(-1, 16), False)
    return dec.reshape(N, G) * sc + lo, 4.0 + 32.0 / G

def quantize_groups(g, method):
    N, G = g.shape
    if method == "fp16":  return g.half().float(), 16.0
    if method == "int8":
        sc = (g.abs().amax(-1, keepdim=True) / 127).clamp(min=1e-8).half().float()
        return (g / sc).round().clamp(-127, 127) * sc, 8.0 + 16.0 / G
    if method == "int4s":
        sc = (g.abs().amax(-1, keepdim=True) / 7).clamp(min=1e-8).half().float()
        return (g / sc).round().clamp(-8, 7) * sc, 4.0 + 16.0 / G
    if method == "int4a":
        lo = g.amin(-1, keepdim=True).half().float(); sc = ((g.amax(-1, keepdim=True) - lo) / 15).clamp(min=1e-8).half().float()
        return (((g - lo) / sc).round().clamp(0, 15)) * sc + lo, 4.0 + 32.0 / G
    if method == "bc5u_raw": return _bc5(g, False, "raw")
    if method == "bc5s_raw": return _bc5(g, True, "raw")
    if method == "bc5u_scale": return _bc5(g, False, "scale")
    if method == "bc5s_scale": return _bc5(g, True, "scale")
    raise ValueError(method)

def quantize(X, method, layout="token", G=64):
    if method == "fp16": return X.half().float(), 16.0
    g, meta = to_groups(X.float(), layout, G)
    y, bits = quantize_groups(g, method)
    return from_groups(y, meta), bits

def quantize_kv_shared(K, V, layout, G):
    """RG-pair layout with ONE shared FP16 scale per (K group, V group) pair (K in R, V in G). Separate-scale case == bc5s_scale."""
    gk, mk = to_groups(K.float(), layout, G); gv, mv = to_groups(V.float(), layout, G)
    sc = torch.maximum(gk.abs().amax(-1, keepdim=True), gv.abs().amax(-1, keepdim=True)).clamp(min=1e-8).half().float()
    dk, *_ = encode_decode((gk / sc).clamp(-1, 1).reshape(-1, 16), True); dv, *_ = encode_decode((gv / sc).clamp(-1, 1).reshape(-1, 16), True)
    return from_groups(dk.reshape(-1, G) * sc, mk), from_groups(dv.reshape(-1, G) * sc, mv), 4.0 + 8.0 / G
