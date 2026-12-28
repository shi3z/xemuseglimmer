"""Phase 1c (review follow-up): equal-bit INT4 baselines, K/V-separated quantisation, two corpora, more sequences, per-sequence spread.
usage: ppl_eval2.py <suite: equalbit|kvsplit> <out.csv>"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, csv, time, glob, statistics
import torch.nn.functional as F
torch.set_num_threads(10)
import collect_and_grid as cg
from quant import quantize
from transformers import AutoModelForCausalLM, AutoTokenizer
S = 1024
root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
def corpus(name, tok, nseq):
    if name == "docs": fs = sorted(glob.glob(root + "/docs/**/*.md", recursive=True) + glob.glob(root + "/*.md"))
    else: fs = sorted(glob.glob(root + "/packaging/xpu/**/*.py", recursive=True) + glob.glob(root + "/packaging/xpu/patches/**/*.diff", recursive=True))   # code corpus
    ids = tok("\n\n".join(open(f, errors="ignore").read() for f in fs), return_tensors="pt").input_ids[0]
    n = min(nseq, len(ids) // S); return [ids[i * S:(i + 1) * S][None] for i in range(n)]
def make_q(ks, vs):
    if ks is None and vs is None: return None
    def f(key, value, li):
        B, H, Sq, D = key.shape
        flat = lambda X: X[0].permute(1, 0, 2).reshape(Sq, H * D); back = lambda X: X.reshape(Sq, H, D).permute(1, 0, 2)[None].to(key.dtype)
        k2 = back(quantize(flat(key), *ks)[0]) if ks else key; v2 = back(quantize(flat(value), *vs)[0]) if vs else value
        return k2, v2
    return f
T = lambda m, G, lay="token": (m, lay, G)
if sys.argv[1] == "equalbit":
    CFG = [("none", None, None), ("int8 G64", T("int8", 64), T("int8", 64)), ("int4a G256 (4.12 bpv)", T("int4a", 256), T("int4a", 256)), ("int4a G128 (4.25 bpv)", T("int4a", 128), T("int4a", 128)),
           ("int4s G64 (4.25 bpv)", T("int4s", 64), T("int4s", 64)), ("int4a G64 (4.50 bpv)", T("int4a", 64), T("int4a", 64)),
           ("bc5s raw (4.00 bpv)", T("bc5s_raw", 64), T("bc5s_raw", 64)), ("bc5s +scale G64 (4.25 bpv)", T("bc5s_scale", 64), T("bc5s_scale", 64)), ("bc5u raw (4.00 bpv)", T("bc5u_raw", 64), T("bc5u_raw", 64))]
    CORP = [("docs", 6), ("code", 4)]
else:
    CFG = [("none", None, None)]
    for lay in ("token", "channel", "mixed"):
        for nm, m, G in (("bc5s+scale G64", "bc5s_scale", 64), ("int4a G128", "int4a", 128), ("int4s G64", "int4s", 64)):
            CFG += [(f"{nm} {lay} K-only", T(m, G, lay), None), (f"{nm} {lay} V-only", None, T(m, G, lay))]
    CORP = [("docs", 3)]
tok = AutoTokenizer.from_pretrained(cg.MP)
model = AutoModelForCausalLM.from_pretrained(cg.MP, torch_dtype=torch.float32, attn_implementation="bc5exp").eval()
rows = []
for cname, nseq in CORP:
    seqs = corpus(cname, tok, nseq); print(cname, "sequences", len(seqs), flush=True)
    cg.CAP.clear(); ref = []
    with torch.no_grad():
        for s in seqs: ref.append(F.log_softmax(model(s).logits[0, :-1].float(), -1))
    base_nll = [-lr.gather(-1, s[0, 1:, None]).mean().item() for lr, s in zip(ref, seqs)]
    for name, ks, vs in CFG:
        t0 = time.time(); cg.CAP["quant"] = make_q(ks, vs); nll = []; kl = []; ag = []
        with torch.no_grad():
            for s, lr in zip(seqs, ref):
                lq = F.log_softmax(model(s).logits[0, :-1].float(), -1)
                nll.append(-lq.gather(-1, s[0, 1:, None]).mean().item()); kl.append((lr.exp() * (lr - lq)).sum(-1).mean().item()); ag.append((lq.argmax(-1) == lr.argmax(-1)).float().mean().item())
        dppl = [float(torch.tensor(a).exp() - torch.tensor(b).exp()) for a, b in zip(nll, base_nll)]
        r = {"corpus": cname, "n_seq": len(seqs), "config": name, "ppl_mean": float(torch.tensor(nll).exp().mean()), "ppl_delta_mean": statistics.mean(dppl), "ppl_delta_sd": statistics.pstdev(dppl),
             "kl_mean": statistics.mean(kl), "kl_sd": statistics.pstdev(kl), "kl_per_seq": " ".join("%.4f" % x for x in kl), "top1": statistics.mean(ag)}
        rows.append(r); print(r["corpus"], name, "ppl %.3f dppl %+.3f kl %.4f±%.4f top1 %.3f" % (r["ppl_mean"], r["ppl_delta_mean"], r["kl_mean"], r["kl_sd"], r["top1"]), "%.0fs" % (time.time() - t0), flush=True)
        with open(sys.argv[2], "w", newline="") as f: w = csv.DictWriter(f, fieldnames=list(r.keys())); w.writeheader(); w.writerows(rows)
