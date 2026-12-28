"""Phase 1a: collect real post-RoPE K/V/Q from a local LLM and evaluate the full quantiser grid at tensor/attention level."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, json, sys, itertools, csv, time, glob, os
import torch.nn.functional as F
torch.set_num_threads(6)
from transformers import AutoModelForCausalLM, AutoTokenizer, AttentionInterface
from quant import quantize, quantize_kv_shared
MP = glob.glob("/data/hf_cache/hub/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/*")[0]
def get_text(n_tok, tok, nseq):
    # corpus: English technical prose = the repo's own markdown docs (no parquet reader available offline); fixed file order
    root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    fs = sorted(glob.glob(root + "/docs/**/*.md", recursive=True) + glob.glob(root + "/*.md"))
    txt = "\n\n".join(open(f, errors="ignore").read() for f in fs)
    ids = tok(txt, return_tensors="pt").input_ids[0]
    assert len(ids) >= n_tok * nseq, len(ids)
    return [ids[i * n_tok:(i + 1) * n_tok][None] for i in range(nseq)]
CAP = {}
def attn_fn(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kw):
    li = module.layer_idx
    if CAP.get("capture"): CAP.setdefault("L", {})[li] = (query.detach().clone(), key.detach().clone(), value.detach().clone())
    q = CAP.get("quant")
    if q is not None:
        key, value = q(key, value, li)
    rep = query.shape[1] // key.shape[1]
    k = key.repeat_interleave(rep, 1); v = value.repeat_interleave(rep, 1)
    o = F.scaled_dot_product_attention(query, k, v, is_causal=True, scale=scaling)
    return o.transpose(1, 2).contiguous(), None
AttentionInterface.register("bc5exp", attn_fn)
if __name__ == "__main__":
    S = 1024
    tok = AutoTokenizer.from_pretrained(MP)
    model = AutoModelForCausalLM.from_pretrained(MP, torch_dtype=torch.float32, attn_implementation="bc5exp").eval()
    seq = get_text(S, tok, 1)[0]
    CAP.clear(); CAP["capture"] = True
    with torch.no_grad(): model(seq)
    CAP["capture"] = False
    L = CAP["L"]; nl = len(L); H, KVH = L[0][0].shape[1], L[0][1].shape[1]
    print("layers", nl, "q heads", H, "kv heads", KVH, "dim", L[0][1].shape[-1], flush=True)
    torch.save({k: tuple(t.half() for t in v) for k, v in L.items()}, "results/kv_capture_1seq.pt")   # fp16 capture for reuse (~60 MB)
    methods = ["int8", "int4s", "int4a", "bc5u_raw", "bc5s_raw", "bc5u_scale", "bc5s_scale"]
    Gs = [16, 32, 64, 128, 256]; layouts = ["token", "channel", "mixed"]
    rows = []
    def evaluate(name, layout, G, fn):
        t0 = time.time(); m = {"cosK": [], "cosV": [], "rmseK": [], "rmseV": [], "nrmseK": [], "nrmseV": [], "attn_rel": [], "attn_cos": []}
        bits = None
        for li in range(nl):
            q, k, v = L[li]; B, Hh, Sq, D = q.shape; kvh = k.shape[1]
            K = k[0].permute(1, 0, 2).reshape(Sq, kvh * D); V = v[0].permute(1, 0, 2).reshape(Sq, kvh * D)
            Kq, Vq, bits = fn(K, V)
            for X, Xq, tag in ((K, Kq, "K"), (V, Vq, "V")):
                m["cos" + tag].append(F.cosine_similarity(X, Xq, dim=-1).mean().item())
                m["rmse" + tag].append(((X - Xq) ** 2).mean().sqrt().item()); m["nrmse" + tag].append((((X - Xq) ** 2).mean().sqrt() / (X ** 2).mean().sqrt()).item())
            kq = Kq.reshape(Sq, kvh, D).permute(1, 0, 2)[None]; vq = Vq.reshape(Sq, kvh, D).permute(1, 0, 2)[None]
            rep = Hh // kvh
            o0 = F.scaled_dot_product_attention(q, k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1), is_causal=True)
            o1 = F.scaled_dot_product_attention(q, kq.repeat_interleave(rep, 1), vq.repeat_interleave(rep, 1), is_causal=True)
            m["attn_rel"].append(((o1 - o0).norm() / o0.norm()).item()); m["attn_cos"].append(F.cosine_similarity(o0.flatten(0, 2), o1.flatten(0, 2), dim=-1).mean().item())
        r = {"method": name, "layout": layout, "group": G, "bits_per_value": round(bits, 4), "compression_vs_fp16": round(16 / bits, 3)}
        r.update({k: sum(v) / len(v) for k, v in m.items()}); rows.append(r)
        print(name, layout, G, "bpv %.2f" % bits, "nrmseK %.4f nrmseV %.4f attn_rel %.4f" % (r["nrmseK"], r["nrmseV"], r["attn_rel"]), "%.0fs" % (time.time() - t0), flush=True)
    evaluate("fp16", "-", 0, lambda K, V: (K.half().float(), V.half().float(), 16.0))
    for meth, layout, G in itertools.product(methods, layouts, Gs):
        if meth in ("bc5u_raw", "bc5s_raw") and G != 64: continue   # raw (per-tensor affine) has no group parameter; only block layout matters
        evaluate(meth, layout, G, lambda K, V, meth=meth, layout=layout, G=G: (lambda a, b: (a[0], b[0], (a[1] + b[1]) / 2))(quantize(K, meth, layout, G), quantize(V, meth, layout, G)))
    for layout, G in itertools.product(layouts, Gs):   # RG pair with a K/V-shared scale
        evaluate("bc5s_kvshared", layout, G, lambda K, V, layout=layout, G=G: quantize_kv_shared(K, V, layout, G))
    with open("results/phase1_tensor_grid.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
