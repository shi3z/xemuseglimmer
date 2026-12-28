#!/usr/bin/env python3
"""Hierarchical KV-sharing workload (Round 11 Phase 4): root prefix R shared by everybody, K groups each reading a different document D_k appended to R, M child agents per group with distinct questions.
All K*M agents arrive in one burst (no checkpoint exists). Modes: independent (prefix cache off), naive (cache on, no single-flight), native (cache on + SERVING_SF_TOKENS single-flight in the runtime).
usage: hier_bench.py <work> <out.jsonl> <name> <K groups> <M children> <root tokens> <doc tokens> MODE=independent|naive|native [NEW=32]"""
import json, os, re, sys, threading, time, glob, queue, subprocess
W, OUT, NAME, K, M, RT, DT = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7]); X = dict(a.split("=", 1) for a in sys.argv[8:]); MODE = X.get("MODE", "native"); NEW = int(X.get("NEW", "32")); CPT = 4.3
POOL = open(f"{W}/r3/inc/A128k.txt", errors="replace").read(); root = POOL[: int(RT * CPT)]
def doc(k): n = int(DT * CPT); off = 300000 + k * (n + 777); return POOL[off:off + n]
QS = ["List three facts stated in the last section.", "Which person or place is mentioned first in the last section?", "Summarise the last section in one sentence.", "Name one tool mentioned in the last section.", "What is the main topic of the last section?", "Write one question a reader might ask about the last section."]
TOK = os.path.expanduser("~/xemuseglimmer/muse-inference/tokenizers/glimmer_1_5/tokenizer.json"); BD = f"{W}/b7/executorch/backends/native/runtime/engine/ggml/ggml/backends"; R = f"{W}/b7/examples/models/muse-glimmer-batching/muse_glimmer_batching_worker"
N = K * M; env = dict(os.environ, MUSE_MAX_STEP_TOKENS="512", MUSE_WARMUP="0", KV_PREALLOC="auto", KV_WIN_SLOTS=str(min(N, 12) * 2800 + 4096))
if MODE == "native": env["SERVING_SF_TOKENS"] = "1000"; env["SERVING_SF_LOG"] = "1"
cmd = [R, "-backend", "native", "-backend_dir", BD, "-pte", f"{W}/model/native-int4/model.ptn", "-tokenizer", TOK, "-native_device", "sycl:1", "-max_session_tokens", str(RT + DT + 2500), "-max_sessions", str(N + 4), "-max_decode_sequences", str(min(N, 8)), "-max_inflight_requests", str(N + 6)]
if MODE != "independent": cmd += ["-prefix_cache_entries", "8", "-prefix_checkpoint_prompt_end", "every", "-prefix_capture_slots", X.get("CAPS", "2")]
pr = subprocess.Popen(cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(f"{W}/r3/hb_{NAME}.err", "w"), text=True, bufsize=1)
ev = {}; lock = threading.Lock(); ready = threading.Event(); rc = [0]
def rd():
    for ln in pr.stdout:
        try: m = json.loads(ln)
        except Exception: continue
        if m.get("ready"): ready.set(); continue
        with lock: q = ev.get(m.get("request_id"))
        if q is not None: q.put((time.time(), m))
threading.Thread(target=rd, daemon=True).start(); ready.wait(900)
peak = [0]; alive = [True]
def vram(pid):
    tot, seen = 0, set()
    for f in glob.glob(f"/proc/{pid}/fdinfo/*"):
        try: t = open(f).read()
        except OSError: continue
        m = re.search(r"drm-client-id:\s*(\d+)", t)
        if not m or m[1] in seen: continue
        seen.add(m[1])
        for mm in re.finditer(r"drm-total-vram\d*:\s*(\d+)\s*(\w+)", t): tot += int(mm[1]) * {"KiB": 1024, "MiB": 1 << 20, "GiB": 1 << 30}.get(mm[2], 1)
    return tot
threading.Thread(target=lambda: [(peak.__setitem__(0, max(peak[0], vram(pr.pid))), time.sleep(0.25)) for _ in iter(lambda: alive[0], False)], daemon=True).start()
res = [None] * N; t0 = time.time()
def agent(g, c, a):
    prompt = root + "\n\n=== Document %d ===\n" % g + doc(g) + "\n\nQuestion about the last section: " + QS[c % len(QS)]
    with lock: rc[0] += 1; rid = rc[0]; ev[rid] = queue.Queue()
    ts = time.time(); pr.stdin.write(json.dumps(dict(op="generate", request_id=rid, session_id=f"a{a}", prompt=prompt, max_new_tokens=NEW, temperature=1.0, top_p=0.95, top_k=64, seed=100 + a, stop=["<|eot|>"])) + "\n"); pr.stdin.flush()
    first = None; ntok = 0
    while True:
        t, m = ev[rid].get(timeout=3600)
        if "token" in m: first = first or t; ntok += 1
        elif m.get("done") or "error" in m: res[a] = dict(group=g, child=c, ttft=(first or t) - ts, wall=t - ts, done=m); return
ths = [threading.Thread(target=agent, args=(g, c, g * M + c)) for g in range(K) for c in range(M)]; [t.start() for t in ths]; [t.join() for t in ths]; wall = time.time() - t0; alive[0] = False
pf = sum((r["done"].get("prefilled_prompt_tokens", 0) or 0) for r in res); ru = sum((r["done"].get("reused_prompt_tokens", 0) or 0) for r in res); pt = sum((r["done"].get("prompt_tokens", 0) or 0) for r in res)
tt = sorted(r["ttft"] for r in res); ideal = RT + K * DT + N * 40
row = dict(name=NAME, mode=MODE, groups=K, children=M, agents=N, root_tokens=RT, doc_tokens=DT, wall_s=wall, prefilled_tokens=pf, reused_tokens=ru, prompt_tokens=pt, ideal_prefill_tokens=ideal, prefill_efficiency=ideal / max(1, pf), ttft_p50=tt[len(tt) // 2], ttft_p95=tt[int(.95 * (len(tt) - 1))], peak_vram_gib=peak[0] / 2**30, errors=sum(1 for r in res if "error" in r["done"]),
           sf_events={k: sum(1 for l in open(f"{W}/r3/hb_{NAME}.err", errors="replace") if f"[single_flight] {k}" in l) for k in ("own", "park", "release", "transfer", "timeout")} if MODE == "native" else None)
print(json.dumps(row)); open(OUT, "a").write(json.dumps(row) + "\n")
try: pr.stdin.close()
except Exception: pass
time.sleep(1); pr.terminate()
