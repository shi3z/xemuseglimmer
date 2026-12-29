"""Tensor-level BC5 / INT4 / INT8 evaluation on REAL Muse-Glimmer-1.5-30B KV dumped by dump_glimmer_kv.py.
usage: eval_glimmer_kv.py <dumpdir> <out.csv>.  Metrics: cosine, nRMSE per K/V, and an attention-logit/output error PROXY.
Proxy: no queries are dumped, so queries are the K rows of the last 256 positions of the same KV head (self-attention proxy, causal). It is NOT the model's attention error."""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np, torch, csv, itertools, time
import torch.nn.functional as F
from quant import quantize, quantize_kv_shared
torch.set_num_threads(6)
D, OUT = sys.argv[1:3]; VALID = int(sys.argv[3]) if len(sys.argv) > 3 else 2816   # valid rows = prompt tokens (2932) minus margin, multiple of 256
man = [l.split() for l in open(f"{D}/manifest.txt") if not l.startswith("#")]
layers = {}
for li, win, ring, typ, hd, nkv, rows, cap, kv in man: layers.setdefault(int(li), {"win": int(win), "type": typ, "hd": int(hd), "nkv": int(nkv), "rows": int(rows)})
def load(li, w):
    m = layers[li]; a = np.fromfile(f"{D}/L{li}_{w}.f16", dtype=np.float16).reshape(m["nkv"], m["rows"], m["hd"])
    return torch.from_numpy(a.astype(np.float32)).permute(1, 0, 2).reshape(m["rows"], m["nkv"] * m["hd"])   # [rows, nkv*hd]
sel = sorted(layers)
glob_l = [l for l in sel if layers[l]["win"] == 0]; sw_l = [l for l in sel if layers[l]["win"] != 0]
print("layers dumped", len(sel), "global", len(glob_l), "sliding(flat)", len(sw_l), {k: layers[sel[0]][k] for k in ("type", "hd", "nkv", "rows")}, flush=True)
pick = glob_l[::max(1, len(glob_l) // 6)][:6] + sw_l[::max(1, len(sw_l) // 6)][:6]   # a spread of layers keeps runtime bounded
rows = []
def ev(name, layout, G, fn):
    acc = {"nK": [], "nV": [], "cK": [], "cV": [], "ql_err": [], "ao_err": []}; bits = None
    for li in pick:
        K, V = load(li, "k"), load(li, "v"); S = min(K.shape[0], VALID) // 256 * 256; K, V = K[:S], V[:S]   # rows beyond the prompt hold no data
        Kq, Vq, bits = fn(K, V)
        for X, Xq, t in ((K, Kq, "K"), (V, Vq, "V")):
            acc["n" + t].append((((X - Xq) ** 2).mean().sqrt() / (X ** 2).mean().sqrt()).item()); acc["c" + t].append(F.cosine_similarity(X, Xq, dim=-1).mean().item())
        m = layers[li]; hd, nkv = m["hd"], m["nkv"]; r = lambda X: X.reshape(S, nkv, hd).permute(1, 0, 2)
        k, v, kq, vq = r(K), r(V), r(Kq), r(Vq); q = k[:, -256:]
        s0 = (q @ k.transpose(1, 2)) / hd ** 0.5; s1 = (q @ kq.transpose(1, 2)) / hd ** 0.5
        mask = torch.triu(torch.ones(256, S, dtype=torch.bool), diagonal=S - 256 + 1); s0 = s0.masked_fill(mask, -1e9); s1 = s1.masked_fill(mask, -1e9)
        acc["ql_err"].append(((s1 - s0)[:, ~mask[0]] if False else (s1 - s0).masked_fill(mask, 0)).norm().item() / s0.masked_fill(mask, 0).norm().item())
        o0 = torch.softmax(s0, -1) @ v; o1 = torch.softmax(s1, -1) @ vq; acc["ao_err"].append(((o1 - o0).norm() / o0.norm()).item())
    r_ = {"method": name, "layout": layout, "group": G, "bits_per_value": round(bits, 3), "compression_vs_fp16": round(16 / bits, 3)}; r_.update({k: float(np.mean(v)) for k, v in acc.items()}); rows.append(r_)
    print(name, layout, G, "bpv %.2f nK %.3f nV %.3f attn_proxy %.3f" % (bits, r_["nK"], r_["nV"], r_["ao_err"]), flush=True)
    with open(OUT, "w", newline="") as f: w = csv.DictWriter(f, fieldnames=list(r_.keys())); w.writeheader(); w.writerows(rows)
ev("fp16", "-", 0, lambda K, V: (K, V, 16.0))
for layout in ("token", "channel", "mixed"):
    for meth, G in [("int8", 64), ("int4s", 64), ("int4a", 64), ("int4a", 16), ("bc5u_raw", 64), ("bc5s_raw", 64), ("bc5s_scale", 16), ("bc5s_scale", 32), ("bc5s_scale", 64), ("bc5s_scale", 128), ("bc5s_scale", 256), ("bc5u_scale", 64)]:
        ev(meth, layout, G, lambda K, V, meth=meth, layout=layout, G=G: (lambda a, b: (a[0], b[0], (a[1] + b[1]) / 2))(quantize(K, meth, layout, G), quantize(V, meth, layout, G)))
    ev("bc5s_kvshared", layout, 64, lambda K, V, layout=layout: quantize_kv_shared(K, V, layout, 64))
