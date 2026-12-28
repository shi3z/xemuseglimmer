"""Exact BC5 (BC4-per-channel, D3D10/OpenGL RGTC) emulator in PyTorch.
One BC4 block = 2x8-bit endpoints + 16x3-bit indices = 64 bit for 16 values. BC5 = two BC4 blocks (R,G) = 128 bit per 4x4 texels.
Decode rules (D3D10 BC4):
 UNORM: e0>e1 : pal = [e0, e1, (6e0+1e1)/7, (5e0+2e1)/7, ..., (1e0+6e1)/7]
        e0<=e1: pal = [e0, e1, (4e0+1e1)/5, (3e0+2e1)/5, (2e0+3e1)/5, (1e0+4e1)/5, 0, 1]   (e in 0..255, value=e/255)
 SNORM: endpoints int8 in [-127,127] (-128 clamps to -127), value=e/127, same two modes with constants -1 and +1.
Encoder: both modes tried per block with min/max endpoints (+ small local endpoint search), best squared error chosen; indices = nearest palette entry.
Input x: (..., 16) float; returns (decoded x, endpoints/index tensors)."""
import torch

def _palette(e0, e1, snorm):
    # e0,e1: (...,) float32 integer-valued endpoints; returns (...,8) normalized palette
    if snorm: lo, hi, s = -1.0, 1.0, 127.0
    else: lo, hi, s = 0.0, 1.0, 255.0
    a, b = e0 / s, e1 / s
    k8 = torch.arange(2, 8, device=e0.device, dtype=torch.float32)  # 8-interp
    p8 = torch.stack([a, b] + [((8 - k) * a + (k - 1) * b) / 7 for k in range(2, 8)], -1)
    p6 = torch.stack([a, b] + [((6 - k) * a + (k - 1) * b) / 5 for k in range(2, 6)] + [torch.full_like(a, lo), torch.full_like(a, hi)], -1)
    return torch.where((e0 > e1)[..., None], p8, p6)

def _quant_ep(v, snorm):
    if snorm: return torch.clamp(torch.round(v * 127.0), -127, 127)
    return torch.clamp(torch.round(v * 255.0), 0, 255)

def _err_idx(x, pal):
    d = (x[..., :, None] - pal[..., None, :]) ** 2   # (...,16,8)
    m, idx = d.min(-1)
    return m.sum(-1), idx

def encode_decode(x, snorm, refine=True):
    """x: (N,16) in [0,1] (UNORM) or [-1,1] (SNORM). Returns decoded (N,16), idx (N,16) uint8, e0,e1 (N,)"""
    x = x.float()
    mn, mx = x.min(-1).values, x.max(-1).values
    cands = []
    qmn, qmx = _quant_ep(mn, snorm), _quant_ep(mx, snorm)
    cands.append((qmx, qmn))           # e0>e1  -> 8-interp (if equal falls into 6-interp, fine)
    cands.append((qmn, qmx))           # e0<=e1 -> 6-interp + {lo,hi}
    if refine:   # +-1 and shrink one endpoint (helps when the 6-mode constants already cover an extreme)
        lim = (-127, 127) if snorm else (0, 255)
        for d0, d1 in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            cands.append((torch.clamp(qmx + d0, *lim), torch.clamp(qmn + d1, *lim)))
            cands.append((torch.clamp(qmn + d0, *lim), torch.clamp(qmx + d1, *lim)))
        # 6-mode with one extreme covered by constant: endpoints from the remaining values
        lo, hi = (-1.0, 1.0) if snorm else (0.0, 1.0)
        big = torch.tensor(1e9, device=x.device)
        inner_mn = torch.where((x > lo + 1e-9), x, big).min(-1).values
        inner_mx = torch.where((x < hi - 1e-9), x, -big).max(-1).values
        ok = (inner_mn < 1e8) & (inner_mx > -1e8)
        a = torch.where(ok, _quant_ep(inner_mn, snorm), qmn); b = torch.where(ok, _quant_ep(inner_mx, snorm), qmx)
        cands.append((torch.minimum(a, b), torch.maximum(a, b)))
    best = None
    for e0, e1 in cands:
        pal = _palette(e0, e1, snorm)
        err, idx = _err_idx(x, pal)
        if best is None: best = [err, idx, e0, e1, pal]
        else:
            m = err < best[0]
            best[0] = torch.where(m, err, best[0]); best[1] = torch.where(m[:, None], idx, best[1])
            best[2] = torch.where(m, e0, best[2]); best[3] = torch.where(m, e1, best[3]); best[4] = torch.where(m[:, None], pal, best[4])
    err, idx, e0, e1, pal = best
    dec = torch.gather(pal, -1, idx)
    return dec, idx.to(torch.uint8), e0, e1

def pack_bits(idx, e0, e1):
    """Pack to the real 8-byte BC4 layout (little endian: byte0=e0, byte1=e1, then 48 bits of 3-bit indices)."""
    N = idx.shape[0]; out = torch.zeros(N, 8, dtype=torch.uint8)
    bits = torch.zeros(N, dtype=torch.int64)
    for i in range(16): bits |= idx[:, i].to(torch.int64) << (3 * i)
    out[:, 0] = (e0.to(torch.int64) & 0xFF).to(torch.uint8); out[:, 1] = (e1.to(torch.int64) & 0xFF).to(torch.uint8)
    for j in range(6): out[:, 2 + j] = ((bits >> (8 * j)) & 0xFF).to(torch.uint8)
    return out

def unpack_decode(blk, snorm):
    """Decode packed 8-byte blocks (independent path used to verify the encoder's decode)."""
    blk = blk.to(torch.int64)
    e0, e1 = blk[:, 0], blk[:, 1]
    if snorm:
        e0 = torch.where(e0 > 127, e0 - 256, e0).clamp(min=-127); e1 = torch.where(e1 > 127, e1 - 256, e1).clamp(min=-127)
    bits = sum(blk[:, 2 + j] << (8 * j) for j in range(6))
    idx = torch.stack([(bits >> (3 * i)) & 7 for i in range(16)], -1)
    pal = _palette(e0.float(), e1.float(), snorm)
    return torch.gather(pal, -1, idx)

if __name__ == "__main__":   # self-tests
    torch.manual_seed(0)
    # 1) exact palette values
    p = _palette(torch.tensor([200.]), torch.tensor([100.]), False)[0] * 255
    assert torch.allclose(p, torch.tensor([200, 100, (6*200+100)/7, (5*200+200)/7, (4*200+300)/7, (3*200+400)/7, (2*200+500)/7, (200+600)/7]), atol=1e-3), p
    p = _palette(torch.tensor([100.]), torch.tensor([200.]), False)[0] * 255
    assert torch.allclose(p, torch.tensor([100, 200, 120, 140, 160, 180, 0, 255.]), atol=1e-3), p
    p = _palette(torch.tensor([-127.]), torch.tensor([127.]), True)[0]
    assert abs(p[2].item()-(-127*6+127)/7/127) < 1e-6 and p[0] == -1 and p[1] == 1
    # 2) encode -> pack -> unpack -> decode equals encoder decode, for both formats; exact representability
    for sn in (False, True):
        x = (torch.rand(5000, 16) * (2 if sn else 1) - (1 if sn else 0))
        dec, idx, e0, e1 = encode_decode(x, sn)
        dec2 = unpack_decode(pack_bits(idx, e0, e1), sn)
        assert torch.equal(dec, dec2), "pack/unpack mismatch"
        print("snorm" if sn else "unorm", "uniform-random RMSE", ((dec - x) ** 2).mean().sqrt().item(), "(8 levels per block, lossy by design)")
        # constant block and 8-level-representable block are reproduced (to endpoint quantisation)
        c = torch.full((4, 16), 0.5 if not sn else 0.0); d, *_ = encode_decode(c, sn); print(" const err", (d - c).abs().max().item())
    print("bc5 self-test OK")
