#!/usr/bin/env python3
"""Per-cycle GPU timeline of a DFlash decode from a unitrace --chrome-device-logging JSON: splits the device ops of the last decode cycles into
bursts (idle gap > 300 us), labels the draft burst (the one with the most ops of the two big ones preceding/following) by op count, and prints
span, busy time and kernel-class breakdown. usage: ut_cycle.py <trace.json> [cycles=8]"""
import collections, json, re, sys
d = json.load(open(sys.argv[1])); ev = d["traceEvents"] if isinstance(d, dict) else d; N = int(sys.argv[2]) if len(sys.argv) > 2 else 8
ks = sorted([e for e in ev if e.get("ph") == "X" and e.get("cat") == "gpu_op"], key=lambda e: e["ts"])
bursts = []; cur = [ks[0]]; end = ks[0]["ts"] + ks[0]["dur"]
for e in ks[1:]:
    if e["ts"] - end > 300: bursts.append(cur); cur = []
    cur.append(e); end = max(end, e["ts"] + e["dur"])
bursts.append(cur)
def kind(n):
    n = re.sub(r"\(.*", "", n); l = n.lower()
    for k in ("sgemm", "gemm_f16", "mul_mat_vec", "mul_mat", "mkl_fa_normalize_head", "mkl_fa_pack", "mkl_fa", "flash_attn", "fattn", "rms_norm", "rope", "softmax", "top_k", "dequant", "quantize_row", "set_rows", "pad_f32", "bin_bcast", "cpy", "copy", "props_kernel", "get_rows", "mul"):
        if k in l: return k
    return n[:36]
big = [i for i, b in enumerate(bursts) if len(b) > 500]
# decode cycles = alternating (draft, verify) big bursts at the end: the smaller op-count burst of each adjacent pair is the draft
pairs = [(big[i], big[i + 1]) for i in range(len(big) - 1) if len(bursts[big[i]]) != len(bursts[big[i + 1]]) and bursts[big[i]][0]["ts"] > ks[-1]["ts"] - 5e6 * N]
print(f"{len(bursts)} bursts; showing the draft burst class breakdown of the last cycles")
sel = [b for b in bursts[-(4 * N):] if 100 < len(b) < 1400]  # draft-sized bursts (fewer ops than the 1561-op verify)
vb = [b for b in bursts[-(4 * N):] if len(b) >= 1300]
def show(name, bs):
    if not bs: return
    span = sum(b[-1]["ts"] + b[-1]["dur"] - b[0]["ts"] for b in bs) / len(bs) / 1000; busy = sum(e["dur"] for b in bs for e in b) / len(bs) / 1000; nops = sum(len(b) for b in bs) / len(bs)
    agg = collections.defaultdict(lambda: [0, 0.0])
    for b in bs:
        for e in b: a = agg[kind(e["name"])]; a[0] += 1; a[1] += e["dur"]
    print(f"{name}: span {span:.2f} ms, device busy {busy:.2f} ms, {nops:.0f} ops/cycle ({len(bs)} cycles)")
    for k, (n, t) in sorted(agg.items(), key=lambda x: -x[1][1])[:11]: print(f"   {k:26s} {n / len(bs):7.1f} ops {t / len(bs) / 1000:7.3f} ms")
show("DRAFT", sel); show("VERIFY", vb)
# cycle accounting: device busy vs idle over the last cycles (draft + verify + small copies, gaps included)
t0 = bursts[-(4 * N)][0]["ts"]; t1 = bursts[-2][-1]["ts"] + bursts[-2][-1]["dur"]; busy = sum(e["dur"] for b in bursts[-(4 * N):-1] for e in b)
print(f"last {N} cycles: wall {(t1 - t0) / 1000 / N:.2f} ms/cycle, device busy {busy / 1000 / N:.2f} ms/cycle, idle {(1 - busy / (t1 - t0)) * 100:.1f} %")
