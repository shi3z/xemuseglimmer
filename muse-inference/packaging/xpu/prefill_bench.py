#!/usr/bin/env python3
"""Prefill baseline: prompt length x (plain | dflash) x (cold | warm), JSON lines.

Usage: prefill_bench.py <build> <model.ptn> <draft.ptn> <tokenizer> <device> <corpus.txt> <out.jsonl> --n 128,512,... --reps 3
  [--mode plain,dflash] [--cold N,N] [--env K=V ...] [--max-big 1]
Prompts are slices of a text corpus (chars ~ tokens * 3.9); the real count is read from the engine's [stats] line.
cold  = first request of a fresh process (pays the ~2.9 s Level Zero module creation);
warm  = MUSE_WARMUP=1: a short generation runs before the timed request.
Per run: prefill_ms (engine accounting = time to first token without queueing), sum and count of graph computes
(RUN_LOG lines, rows > 1), peak VRAM (drm-total-vram fdinfo, 20 Hz), process wall.
Needs the diagnostics patches (RUN_LOG, PROMPT_FILE, MUSE_WARMUP).
"""
import argparse, glob, json, os, re, subprocess, threading, time

def vram(pid):
    tot, seen = 0, set()
    for f in glob.glob(f"/proc/{pid}/fdinfo/*"):
        try: t = open(f).read()
        except OSError: continue
        m = re.search(r"drm-client-id:\s*(\d+)", t)
        if not m or m[1] in seen: continue
        seen.add(m[1])
        for mm in re.finditer(r"drm-total-vram\d*:\s*(\d+)\s*(\w+)", t):
            tot += int(mm[1]) * {"KiB": 1024, "MiB": 1 << 20, "GiB": 1 << 30, "B": 1}.get(mm[2], 1)
    return tot

ap = argparse.ArgumentParser()
for x in ("build", "model", "draft", "tok", "dev", "corpus", "out"): ap.add_argument(x)
ap.add_argument("--n", default="128,512,1024,2048"); ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--mode", default="plain,dflash"); ap.add_argument("--cold", default="")
ap.add_argument("--max-big", type=int, default=1, help="reps for N >= 16384")
ap.add_argument("--env", nargs="*", default=[]); ap.add_argument("--label", default="")
a = ap.parse_args()
R = f"{a.build}/examples/models/muse-glimmer-batching/muse_glimmer_batching_runner"
BD = f"{a.build}/executorch/backends/native/runtime/engine/ggml/ggml/backends"
corpus = open(a.corpus, errors="ignore").read()
out = open(a.out, "a")
extra = dict(e.split("=", 1) for e in a.env)

def run(n_target, mode, cold, pf):
    cmd = [R, "-backend", "native", "-backend_dir", BD, "-pte", a.model, "-tokenizer", a.tok, "-native_device", a.dev,
           "-max_session_tokens", str(max(n_target + 256, 1024)), "-max_new_tokens", "1", "-temperature", "0", "-prompt", "x"]
    if mode == "dflash": cmd += ["-dflash", "-dflash_draft", a.draft]
    env = dict(os.environ, PROMPT_FILE=pf, RUN_LOG="1", SPEC_TIMING="1"); env.update(extra)
    if not cold: env["MUSE_WARMUP"] = "1"
    t0 = time.time()
    p = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    err = []; th = threading.Thread(target=lambda: err.append(p.stderr.read())); th.start()
    peak = 0
    while p.poll() is None:
        peak = max(peak, vram(p.pid)); time.sleep(0.05)
    th.join(); o = err[0]
    st = re.search(r"prompt_tokens=(\d+) prefill_ms=([\d.]+)", o)
    if not st: return {"error": o[-300:]}
    runs = [(int(m[1]), float(m[2])) for m in re.finditer(r"run_log: .*? rows (\d+) graph_compute_ms ([\d.]+)", o)]
    big = [r for r in runs if r[0] > 1]
    return dict(prompt_tokens=int(st[1]), prefill_ms=float(st[2]), calls=len(big), graph_compute_ms=sum(r[1] for r in big),
                chunk_rows=sorted({r[0] for r in big}, reverse=True)[:3], first_call_ms=big[0][1] if big else 0,
                vram_peak_mib=peak / (1 << 20), wall_s=time.time() - t0)

cold_set = {int(x) for x in a.cold.split(",") if x}
for n in [int(x) for x in a.n.split(",")]:
    chars = int(n * 3.9)
    pf = f"{a.out}.prompt{n}.txt"
    # slice the corpus (repeat it when the prompt is longer than the corpus)
    txt = (corpus * (chars // len(corpus) + 1))[:chars]
    open(pf, "w").write(txt)
    for mode in a.mode.split(","):
        plan = [(False, a.reps if n < 16384 else a.max_big)] + ([(True, 1)] if n in cold_set else [])
        for cold, reps in plan:
            for rep in range(reps):
                r = run(n, mode, cold, pf)
                r.update(n_target=n, mode=mode, cold=cold, rep=rep, label=a.label)
                out.write(json.dumps(r) + "\n"); out.flush()
                print(n, mode, "cold" if cold else "warm", rep, r.get("prompt_tokens"), r.get("prefill_ms"), r.get("vram_peak_mib"), r.get("error", ""), flush=True)
    os.remove(pf)
