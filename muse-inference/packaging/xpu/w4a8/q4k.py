import numpy as np
def dequant_q4k(raw, M, K):
    nb = K // 256
    b = np.frombuffer(raw, np.uint8).reshape(M, nb, 144)
    d = b[:, :, 0:2].copy().view(np.float16).astype(np.float32)[..., 0]
    dm = b[:, :, 2:4].copy().view(np.float16).astype(np.float32)[..., 0]
    s = b[:, :, 4:16].astype(np.int32); qs = b[:, :, 16:]
    sc = np.zeros((M, nb, 8), np.int32); mn = np.zeros((M, nb, 8), np.int32)
    for j in range(8):
        if j < 4: sc[..., j] = s[..., j] & 63; mn[..., j] = s[..., j + 4] & 63
        else: sc[..., j] = (s[..., j + 4] & 15) | ((s[..., j - 4] >> 6) << 4); mn[..., j] = (s[..., j + 4] >> 4) | ((s[..., j] >> 6) << 4)
    q = np.zeros((M, nb, 8, 32), np.float32)
    for c in range(4):
        blk = qs[:, :, 32 * c:32 * c + 32]
        q[:, :, 2 * c] = blk & 15; q[:, :, 2 * c + 1] = blk >> 4
    w = d[..., None, None] * sc[..., None] * q - dm[..., None, None] * mn[..., None]
    return w.reshape(M, K)
