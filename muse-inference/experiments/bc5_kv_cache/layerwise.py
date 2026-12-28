"""Per-layer, K-vs-V separated error (Qwen2.5-1.5B): nRMSE of K and of V, attention-output error with ONLY K or ONLY V quantised, and the K/V channel-outlier ratio (max channel RMS / median channel RMS)."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, csv
import torch.nn.functional as F
torch.set_num_threads(10)
import collect_and_grid as cg
from quant import quantize
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained(cg.MP); model = AutoModelForCausalLM.from_pretrained(cg.MP, dtype=torch.float32, attn_implementation="bc5exp").eval()
seq = cg.get_text(1024, tok, 1)[0]; cg.CAP.clear(); cg.CAP["capture"] = True
with torch.no_grad(): model(seq)
L = cg.CAP["L"]; rows = []
for li in sorted(L):
    q, k, v = L[li]; Hh, kvh, Sq, D = q.shape[1], k.shape[1], q.shape[2], k.shape[3]; rep = Hh // kvh
    K = k[0].permute(1, 0, 2).reshape(Sq, kvh * D); V = v[0].permute(1, 0, 2).reshape(Sq, kvh * D)
    ko = (K.pow(2).mean(0).sqrt().max() / K.pow(2).mean(0).sqrt().median()).item(); vo = (V.pow(2).mean(0).sqrt().max() / V.pow(2).mean(0).sqrt().median()).item()
    o0 = F.scaled_dot_product_attention(q, k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1), is_causal=True)
    for lay in ("token", "channel", "mixed"):
        for nm, m, G in (("bc5s_scale64", "bc5s_scale", 64), ("int4a_G128", "int4a", 128), ("int4s_G64", "int4s", 64)):
            Kq = quantize(K, m, lay, G)[0]; Vq = quantize(V, m, lay, G)[0]
            r4 = lambda X: X.reshape(Sq, kvh, D).permute(1, 0, 2)[None]
            def att(kk, vv): return F.scaled_dot_product_attention(q, kk.repeat_interleave(rep, 1), vv.repeat_interleave(rep, 1), is_causal=True)
            e = lambda o: ((o - o0).norm() / o0.norm()).item()
            rows.append({"layer": li, "method": nm, "layout": lay, "nrmse_K": (((K - Kq) ** 2).mean().sqrt() / K.pow(2).mean().sqrt()).item(), "nrmse_V": (((V - Vq) ** 2).mean().sqrt() / V.pow(2).mean().sqrt()).item(),
                         "attn_err_Konly": e(att(r4(Kq), v)), "attn_err_Vonly": e(att(k, r4(Vq))), "K_outlier_ratio": ko, "V_outlier_ratio": vo})
    print("layer", li, "K outlier ratio %.1f V %.1f" % (ko, vo), flush=True)
with open("results/phase1c_layerwise.csv", "w", newline="") as f: w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
