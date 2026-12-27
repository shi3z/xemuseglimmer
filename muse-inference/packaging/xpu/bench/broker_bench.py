#!/usr/bin/env python3
"""Cold-burst multi-agent benchmark for agent_broker.PrefixBroker (Round 10 Phase 3).
usage: broker_bench.py <work> <out.jsonl> <name> <N agents> <shared tokens> <unique tokens> [MODE=naive|single_flight|independent] [MAXACT=8] [NEW=48]
All N agents submit at the same moment with prompt = shared prefix + agent-unique part + a question; NO checkpoint exists beforehand.
naive: prefix cache on, no broker (every agent prefills the prefix concurrently); single_flight: broker seeds the common prefix once; independent: prefix cache off."""
import json, os, re, sys, threading, time, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import agent_broker as B
W, OUT, NAME, N, SH, UN = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]); X = dict(a.split("=", 1) for a in sys.argv[7:])
MODE = X.get("MODE", "single_flight"); MAXACT = int(X.get("MAXACT", str(N))); NEW = int(X.get("NEW", "48")); CPT = 4.3
POOL = open(f"{W}/r3/inc/A128k.txt", errors="replace").read(); shared = POOL[: int(SH * CPT)]
def uniq(a): n = int(UN * CPT); off = 200000 + a * (n + 500); return POOL[off:off + n]
TOK = os.path.expanduser("~/xemuseglimmer/muse-inference/tokenizers/glimmer_1_5/tokenizer.json"); BD = f"{W}/b7/executorch/backends/native/runtime/engine/ggml/ggml/backends"; R = f"{W}/b7/examples/models/muse-glimmer-batching/muse_glimmer_batching_worker"
env = dict(os.environ, MUSE_MAX_STEP_TOKENS="512", MUSE_WARMUP="0", KV_PREALLOC="auto", KV_WIN_SLOTS=str(N * 2800 + 4096))
sess = int(SH + UN + 2500)
cmd = [R, "-backend", "native", "-backend_dir", BD, "-pte", f"{W}/model/native-int4/model.ptn", "-tokenizer", TOK, "-native_device", "sycl:1", "-max_session_tokens", str(sess), "-max_sessions", str(N + 4), "-max_decode_sequences", str(min(N, 8)), "-max_inflight_requests", str(N + 6)]
if MODE != "independent": cmd += ["-prefix_cache_entries", "4", "-prefix_checkpoint_prompt_end", "every", "-prefix_capture_slots", "2"]
errf = open(f"{W}/r3/br_{NAME}.err", "w"); w = B.Worker(cmd, env, errf); w.ready.wait(900)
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
peak = [0]; alive = [True]
def sampler():
    while alive[0]: peak[0] = max(peak[0], vram(w.pr.pid)); time.sleep(0.25)
threading.Thread(target=sampler, daemon=True).start()
br = B.PrefixBroker(w, min_shared_chars=int(SH * CPT * 0.5), max_active=MAXACT, single_flight=(MODE == "single_flight"))
res = [None] * N; t0 = time.time(); QS = "\n\nQuestion: In two sentences, what is the main topic of the text above?"
def agent(a):
    p = shared + "\n" + uniq(a) + QS
    res[a] = br.submit(a, p, NEW, seed=100 + a)
ths = [threading.Thread(target=agent, args=(a,)) for a in range(N)]; [t.start() for t in ths]; [t.join() for t in ths]; wall = time.time() - t0; alive[0] = False
pf = sum((r["done"].get("prefilled_prompt_tokens", 0) or 0) for r in res) + br.stats["seed_prefill_tokens"]; ru = sum((r["done"].get("reused_prompt_tokens", 0) or 0) for r in res); pt = sum((r["done"].get("prompt_tokens", 0) or 0) for r in res)
tt = sorted(r["ttft_total"] for r in res); q = lambda f: tt[min(len(tt) - 1, int(f * len(tt)))]
row = dict(name=NAME, mode=MODE, agents=N, shared_tokens=SH, unique_tokens=UN, max_active=MAXACT, wall_s=wall, total_prefilled_tokens=pf, reused_tokens=ru, prompt_tokens=pt, redundancy=pf / max(1, SH + N * UN), ttft_p50=q(.5), ttft_p95=q(.95), ttft_max=tt[-1], completion_tokens=sum((r["done"].get("completion_tokens", 0) or 0) for r in res), peak_vram_gib=peak[0] / 2**30, broker=br.stats,
           errors=sum(1 for r in res if "error" in r["done"] or not r["text"]))
print(json.dumps(row)); open(OUT, "a").write(json.dumps(row) + "\n")
try: w.pr.stdin.close()
except Exception: pass
time.sleep(1); w.pr.terminate()
