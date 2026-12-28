"""Phase 1b: in-model PPL / logits-KL / top-1 agreement with fake-quantised KV (post-RoPE K and V of every layer and every token are
replaced by their quantise->dequantise value before attention, i.e. a full-prompt simulation of a quantised KV cache)."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, csv, time, glob
import torch.nn.functional as F
torch.set_num_threads(6)
import collect_and_grid as cg
from quant import quantize, quantize_kv_shared
from transformers import AutoModelForCausalLM, AutoTokenizer
S, NSEQ = 1024, 3
CONFIGS = [("none", "-", 0), ("fp16", "-", 0), ("int8", "token", 64), ("int4s", "token", 64), ("int4a", "token", 64), ("int4s", "channel", 64),
           ("bc5u_raw", "token", 64), ("bc5s_raw", "token", 64), ("bc5s_scale", "token", 64), ("bc5s_scale", "token", 16), ("bc5s_scale", "channel", 64), ("bc5s_scale", "mixed", 64),
           ("bc5u_scale", "token", 64), ("bc5s_kvshared", "token", 64), ("int4a", "token", 16), ("int4s", "token", 16)]
def make_q(meth, layout, G):
    if meth == "none": return None
    def f(key, value, li):
        B, KVH, Sq, D = key.shape
        K = key[0].permute(1, 0, 2).reshape(Sq, KVH * D); V = value[0].permute(1, 0, 2).reshape(Sq, KVH * D)
        if meth == "bc5s_kvshared": Kq, Vq, _ = quantize_kv_shared(K, V, layout, G)
        else: Kq, _ = quantize(K, meth, layout, G); Vq, _ = quantize(V, meth, layout, G)
        r = lambda X: X.reshape(Sq, KVH, D).permute(1, 0, 2)[None].to(key.dtype)
        return r(Kq), r(Vq)
    return f
if __name__ == "__main__":
    tok = AutoTokenizer.from_pretrained(cg.MP)
    model = AutoModelForCausalLM.from_pretrained(cg.MP, torch_dtype=torch.float32, attn_implementation="bc5exp").eval()
    seqs = cg.get_text(S, tok, NSEQ)
    ref = []
    cg.CAP.clear()
    with torch.no_grad():
        for s in seqs: ref.append(F.log_softmax(model(s).logits[0, :-1].float(), -1))
    rows = []
    for meth, layout, G in CONFIGS:
        t0 = time.time(); cg.CAP["quant"] = make_q(meth, layout, G)
        nll = []; kl = []; agree = []
        with torch.no_grad():
            for s, lr in zip(seqs, ref):
                lq = F.log_softmax(model(s).logits[0, :-1].float(), -1)
                tgt = s[0, 1:]
                nll.append(-lq.gather(-1, tgt[:, None]).mean().item())
                kl.append((lr.exp() * (lr - lq)).sum(-1).mean().item()); agree.append((lq.argmax(-1) == lr.argmax(-1)).float().mean().item())
        r = {"method": meth, "layout": layout, "group": G, "ppl": float(torch.tensor(nll).mean().exp()), "ppl_per_seq": " ".join("%.3f" % float(torch.tensor(x).exp()) for x in nll),
             "kl_vs_unquantised": sum(kl) / len(kl), "top1_agreement": sum(agree) / len(agree)}
        rows.append(r); print(r, "%.0fs" % (time.time() - t0), flush=True)
        with open("results/phase1_ppl_kl.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(r.keys())); w.writeheader(); w.writerows(rows)
