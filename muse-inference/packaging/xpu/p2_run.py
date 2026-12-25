#!/usr/bin/env python3
"""Evaluate many W4A8 per-layer/per-matrix selections in ONE resident process (selection file re-read between requests, MUSE_LIST_GATE keeps the
runner waiting until the driver has switched it). For every config: teacher-forced KL / top-1 against the stock path on the same prompts, and the prefill time.
usage: p2_run.py <work dir> <out.jsonl> <prompt set: opt|held> <configs.json: [{"name":..,"rules":"gate,up@0-51;..."}]> [chunk=256] [per-process=24]
Reference: a stock (W4A8 off) run of the same prompts, cached as <out dir>/ref_<set>_<chunk>.bin (deleted by hand when not needed)."""
import json, os, re, struct, subprocess, sys, tempfile, time
import numpy as np
W, out, pset, cfgfile = sys.argv[1:5]; chunk = sys.argv[5] if len(sys.argv) > 5 else "256"; per = int(sys.argv[6]) if len(sys.argv) > 6 else 24
R = f"{W}/b7/examples/models/muse-glimmer-batching/muse_glimmer_batching_runner"; BD = f"{W}/b7/executorch/backends/native/runtime/engine/ggml/ggml/backends"
TOK = os.path.expanduser("~/xemuseglimmer/muse-inference/tokenizers/glimmer_1_5/tokenizer.json")
SETS = {"opt": ["code1", "code2", "prose0", "json0", "math0", "prose1"], "all18": ["code1", "code2", "prose0", "json0", "math0", "prose1", "code3", "code4", "code5", "prose2", "prose3", "prose4", "json1", "json2", "json3", "math1", "math2", "math3"], "sweep": ["code1", "prose0"], "sweep1": ["code1"], "sweepL": ["long4k"], "held": ["code3", "code4", "code5", "prose2", "prose3", "prose4", "json1", "json2", "json3", "math1", "math2", "math3"]}
prompts = [f"{W}/r3/qe/{n}.txt" for n in SETS[pset]]; P = len(prompts); warm = f"{W}/r3/qe/code0.txt"; tmp = f"{W}/r3/p2"; os.makedirs(tmp, exist_ok=True)
def load(path):
    D = {}
    with open(path, "rb") as f:
        while True:
            h = f.read(12)
            if len(h) < 12: break
            kind, rows, vocab = struct.unpack("<iii", h); meta = [struct.unpack("<qi", f.read(12)) for _ in range(rows)]
            lg = np.frombuffer(f.read(4 * rows * vocab), dtype=np.float32).reshape(rows, vocab)
            if kind & 0xFF == 0:
                for (p, t), row in zip(meta, lg): D.setdefault(kind >> 8, {})[p] = row.copy()
    return D
def lsm(x): x = x.astype(np.float64); m = x.max(); return x - m - np.log(np.exp(x - m).sum())
def stats(A, B, pairs):  # pairs: [(ref idx, test idx)]
    kl, t1 = [], []
    for ia, ib in pairs:
        if ia not in A or ib not in B: continue
        for p in sorted(set(A[ia]) & set(B[ib])):
            la, lb = lsm(A[ia][p]), lsm(B[ib][p]); kl.append(float((np.exp(la) * (la - lb)).sum())); ok = int(A[ia][p].argmax()) == int(B[ib][p].argmax()); t1.append(ok)
            if not ok: break
    kl = np.array(kl)
    return dict(rows=len(kl), kl_mean=float(kl.mean()), kl_p95=float(np.percentile(kl, 95)), kl_p99=float(np.percentile(kl, 99)), kl_max=float(kl.max()), top1=float(np.mean(t1)))
def run(env_extra, nreq_files, dump, selfile=None, configs=None):
    env = dict(os.environ, PROMPT_FILE=warm, MUSE_WARMUP="0", MUSE_MAX_STEP_TOKENS=chunk, LOGIT_DUMP=dump, MUSE_PROMPT_LIST=":".join(nreq_files)); env.update(env_extra)
    cmd = [R, "-backend", "native", "-backend_dir", BD, "-pte", f"{W}/model/native-int4/model.ptn", "-tokenizer", TOK, "-native_device", "sycl:1", "-max_session_tokens", "4096", "-max_new_tokens", os.environ.get("P2NEW", "8"), "-temperature", "0", "-prompt", "x"]
    if configs is None:
        p = subprocess.run(cmd, env=env, capture_output=True, text=True); return re.findall(r"\[list (\d+)\] prompt_tokens=(\d+) prefill_ms=([\d.]+)", p.stderr)
    gate = f"{tmp}/gate.txt"; open(gate, "w").write(str(P)); open(selfile, "w").write(configs[0]["rules"]); env["MUSE_LIST_GATE"] = gate; env["GGML_SYCL_W4A8_SELFILE"] = selfile
    pr = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True); res = []
    for line in pr.stderr:
        m = re.match(r"\[list (\d+)\] prompt_tokens=(\d+) prefill_ms=([\d.]+)", line)
        if m:
            res.append((int(m[1]), float(m[3])))
            if int(m[1]) % P == 0:
                ci = int(m[1]) // P
                if ci < len(configs): open(selfile, "w").write(configs[ci]["rules"]); time.sleep(0.05); open(gate, "w").write(str((ci + 1) * P))
    pr.wait(); return res
cfgs = json.load(open(cfgfile)); refbin = f"{os.path.dirname(out) or '.'}/ref_{pset}_{chunk}.bin"
if not os.path.exists(refbin):
    run({"GGML_SYCL_W4A8": "0"}, prompts, refbin); print("reference written", refbin, flush=True)
A = load(refbin)
for s in range(0, len(cfgs), per):
    sub = cfgs[s:s + per]; dump = f"{tmp}/dump_{os.getpid()}.bin"; files = [p for _ in sub for p in prompts]
    res = run({"GGML_SYCL_W4A8": "1", "GGML_SYCL_W4A8_MAX_N": os.environ.get("W4MAXN", "640")}, files, dump, f"{tmp}/sel_{os.getpid()}.txt", sub)
    B = load(dump); os.remove(dump); pf = {i: ms for i, ms in res}
    with open(out, "a") as f:
        for ci, c in enumerate(sub):
            pairs = [(j + 1, ci * P + j + 1) for j in range(P)]; r = dict(name=c["name"], rules=c["rules"], set=pset, chunk=chunk, prefill_ms_total=sum(pf.get(ci * P + j + 1, 0) for j in range(P)))
            r.update(stats(A, B, pairs)); f.write(json.dumps(r) + "\n"); print(r["name"], "KL %.5f top1 %.3f prefill %.0f" % (r["kl_mean"], r["top1"], r["prefill_ms_total"]), flush=True)
