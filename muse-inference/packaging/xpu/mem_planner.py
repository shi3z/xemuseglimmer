#!/usr/bin/env python3
"""Memory-budget planner (Phase 3). Per-category model of the device memory of one resident Muse-Glimmer process on a B60, fitted on the per-category probes
(bench/mem_probe.py, MEM_PLAN=1) and validated on the long-context sweep. usage: mem_planner.py <memprobe.jsonl> <ctx_ring.jsonl> <ctx_flat.jsonl> <out.json> [predict ...]
Categories (MiB): resident base (weights + draft constants + runtime, measured as total - free - kv - compute), target K/V, draft K/V, target compute buffers
(linear in the prefill chunk), draft compute buffers, and a fitted process overhead (allocator reservation + transient). K/V sizes are exact: f16, 2 KV heads x 128 x 2 (K,V)
= 1 KiB per row per layer; target 13 global + 39 sliding layers; draft 20 layers, all sliding (windowed table when layer-aware KV is on).
Growth: rows are allocated in steps (x2 to 8192 rows, then x1.25 rounded to 1024) unless KV_PREALLOC reserves the session limit at once."""
import json, sys, numpy as np
probe, ringf, flatf, outf = sys.argv[1:5]
def alloc_rows(want, cap=1 << 20):
    t = 512
    while t < want: t = t * 2 if t < 8192 else ((t * 5 // 4 + 1023) // 1024) * 1024
    return min(t, cap)
def kv_mib(rows, slots):
    """(target MiB, draft MiB) for `rows` allocated rows; slots=0: flat layout."""
    if slots: return (rows * 13 + slots * 39) / 1024, slots * 20 / 1024
    return rows * 52 / 1024, rows * 20 / 1024
P = [json.loads(l) for l in open(probe)]; X, Y, meta = [], [], []
for r in P:
    if not r["ok"] or not r["mem_plan"]: continue
    t = max(r["mem_plan"], key=lambda m: m["compute"]); d = min(r["mem_plan"], key=lambda m: m["compute"]); end = r["mem_plan"][-1]
    kv_t, kv_d, comp_t, comp_d = max(m["kv"] for m in r["mem_plan"] if m["compute"] > 200), max(m["kv"] for m in r["mem_plan"] if m["compute"] <= 200), t["compute"], d["compute"]
    base = (end["total"] - end["free"]) - kv_t - kv_d - comp_t - comp_d   # what is neither K/V nor compute: weights, constants, runtime
    X.append([1.0, comp_t + comp_d]); Y.append(r["peak_mib"] - (kv_t + kv_d)); meta.append((r["tag"], base, kv_t, kv_d, comp_t, comp_d, r["peak_mib"], r["chunk"], r["slots"]))
# unified data set: the probes (DFlash, short context) and the long-context runs (plain / DFlash, ring / flat)
D = []   # (label, features, y_without_kv, kv_included, actual)
for r in P:
    if not r["ok"] or not r["mem_plan"]: continue
    kvt = max(m["kv"] for m in r["mem_plan"] if m["compute"] > 200); kvd = max(m["kv"] for m in r["mem_plan"] if m["compute"] <= 200)
    comp = max(m["compute"] for m in r["mem_plan"]) + min(m["compute"] for m in r["mem_plan"]); rows = alloc_rows(r["prompt_tokens"] + 10)
    D.append(("probe " + r["tag"], [1.0, 1.0, comp, rows / 1000.0], r["peak_mib"] - kvt - kvd, kvt + kvd, r["peak_mib"]))
for f, label in ((ringf, "ring"), (flatf, "flat")):
    for l in open(f):
        r = json.loads(l)
        if not r.get("prompt_tokens"): continue
        rows = alloc_rows(r["prompt_tokens"] + 140); slots = 12288 if label == "ring" else 0; chunk = int(r.get("chunk", 512)); dfl = r["mode"] != "plain"
        kt, kd = kv_mib(rows, slots); comp = 485.7 + (chunk - 512) * 0.2656 + (78.3 if dfl else 0); kv = kt + (kd if dfl else 0)
        D.append((f"{label} {r['ctx']} {r['mode']}", [1.0, 1.0 if dfl else 0.0, comp, rows / 1000.0], r["vram_peak_mib"] - kv, kv, r["vram_peak_mib"]))
X = np.array([d[1] for d in D]); Y = np.array([d[2] for d in D]); KV = np.array([d[3] for d in D]); act = np.array([d[4] for d in D])
coef, *_ = np.linalg.lstsq(X, Y, rcond=None); pred = X @ coef + KV
loo = []
for i in range(len(Y)):
    m = np.arange(len(Y)) != i; c, *_ = np.linalg.lstsq(X[m], Y[m], rcond=None); loo.append(float(X[i] @ c + KV[i] - act[i]))
res = dict(model="peak_MiB = c0 + c_draft*[DFlash] + k_compute*compute_MiB + k_rows*allocated_rows/1000 + KV_MiB (exact K/V sizes)", coef=dict(c0=float(coef[0]), c_draft=float(coef[1]), k_compute=float(coef[2]), k_rows_per_1000=float(coef[3])),
           n=len(D), fit_rms_mib=float(np.sqrt(np.mean((pred - act) ** 2))), loo_rms_mib=float(np.sqrt(np.mean(np.square(loo)))), loo_max_abs_mib=float(np.max(np.abs(loo))), points=[])
for d, pr, lo in zip(D, pred, loo): res["points"].append(dict(label=d[0], actual_mib=float(d[4]), fit_mib=float(pr), loo_pred_mib=float(d[4] + lo), loo_err_mib=lo))
json.dump(res, open(outf, "w"), indent=1)
print(res["model"]); print("coef", {k: round(v, 3) for k, v in res["coef"].items()}, "n", len(D), "fit rms %.0f MiB, leave-one-out rms %.0f MiB (max %.0f)" % (res["fit_rms_mib"], res["loo_rms_mib"], res["loo_max_abs_mib"]))
for p_ in res["points"]:
    if not p_["label"].startswith("probe"): print("%-16s actual %7.0f  leave-one-out prediction %7.0f  error %+6.0f MiB" % (p_["label"], p_["actual_mib"], p_["loo_pred_mib"], p_["loo_err_mib"]))
