#!/usr/bin/env python3
"""Multi-agent KV-sharing benchmark on the multiplexed batching worker (JSONL protocol).
usage: multi_agent_bench.py <work> <out.jsonl> <name> <N agents> <ctx chars-per-token-approx tokens e.g. 8000> <share 0..1> <turns> [KEY=VAL ...]
Each agent has its own session (session_id) whose context = shared part (share*ctx tokens, identical for all agents) + agent-unique part ((1-share)*ctx), then `turns` turns of
generate(NEW tokens) + append a tool-result chunk. Official sampling (temp 1.0, top-p 0.95, top-k 64). Keys: MODE=shared|independent (shared: prefix cache on and the shared part is prefilled once
by a seed request = single-flight prefill, agents then fork it; independent: prefix cache off, every agent prefills its own copy), NEW (default 96), SLOTS (window slots, default auto = N*2800+4096),
CHUNK, DFLASH=1, SEEDOFF."""
import json, os, re, subprocess, sys, threading, time, glob, queue
W, OUT, NAME, N, CTX, SHARE, TURNS = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6]), int(sys.argv[7])
X = dict(a.split("=", 1) for a in sys.argv[8:]); MODE = X.get("MODE", "shared"); NEW = int(X.get("NEW", "96")); CPT = 4.3
POOL = open(f"{W}/r3/inc/A128k.txt", errors="replace").read()
n_sh = int(CTX * SHARE * CPT); n_un = int(CTX * (1 - SHARE) * CPT)
shared = POOL[:n_sh]
def uniq(a): off = 150000 + a * max(n_un, 1000) + 1000 * a; return POOL[off:off + n_un] if off + n_un < len(POOL) else POOL[(off % (len(POOL) - n_un - 1)):][:n_un]
QS = ["Summarise the main topic of the text above in two sentences.", "List three facts stated in the text above.", "Which person or place is mentioned first? Answer briefly.", "Write one question a reader might ask about the text above.", "Name two keywords of the text above."]
TOK = os.path.expanduser("~/xemuseglimmer/muse-inference/tokenizers/glimmer_1_5/tokenizer.json"); BD = f"{W}/b7/executorch/backends/native/runtime/engine/ggml/ggml/backends"
R = f"{W}/b7/examples/models/muse-glimmer-batching/muse_glimmer_batching_worker"
env = dict(os.environ, MUSE_MAX_STEP_TOKENS=X.get("CHUNK", "512"), MUSE_WARMUP="0")
slots = X.get("SLOTS", str(N * 2800 + 4096)); env["KV_WIN_SLOTS"] = slots if slots != "0" else "0"; env["KV_PREALLOC"] = "auto"
env.update({k: v for k, v in X.items() if k.isupper() and k not in ("MODE", "NEW", "SLOTS", "CHUNK", "DFLASH", "SEEDOFF")})
sess = int((CTX + 1000) * 1.0) + 2000 + TURNS * (NEW + 400)
cmd = [R, "-backend", "native", "-backend_dir", BD, "-pte", f"{W}/model/native-int4/model.ptn", "-tokenizer", TOK, "-native_device", "sycl:1", "-max_session_tokens", str(sess), "-max_sessions", str(N + 2),
       "-max_decode_sequences", str(N), "-max_inflight_requests", str(N + 4), "-prefix_cache_entries", "0" if MODE == "independent" else str(X.get("PFX", "4")), "-prefix_checkpoint_prompt_end", "every", "-prefix_capture_slots", "2"]
if MODE == "independent":  # no prefix cache: drop the capture flags as flag+value pairs
    i = cmd.index("-prefix_checkpoint_prompt_end"); del cmd[i:i + 2]; i = cmd.index("-prefix_capture_slots"); del cmd[i:i + 2]
if X.get("DFLASH") == "1": cmd += ["-dflash", "-dflash_draft", f"{W}/model/native-int4/dflash2.ptn", "-dflash_n_draft", "7"]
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
errf = open(f"{W}/r3/ma_{NAME}.err", "w")
pr = subprocess.Popen(cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errf, text=True, bufsize=1)
ev = {}; lock = threading.Lock(); ready = threading.Event(); peak = [0]; alive = [True]; series = []
def reader():
    for ln in pr.stdout:
        try: m = json.loads(ln)
        except Exception: continue
        if m.get("ready"): ready.set(); continue
        rid = m.get("request_id")
        with lock: q = ev.get(rid)
        if q is not None: q.put((time.time(), m))
def sampler():
    t0 = time.time()
    while alive[0]: v = vram(pr.pid); peak[0] = max(peak[0], v); series.append((round(time.time() - t0, 1), v >> 20)); time.sleep(0.25)
threading.Thread(target=reader, daemon=True).start(); threading.Thread(target=sampler, daemon=True).start()
if not ready.wait(900):
    print("worker not ready (rc=%s)" % pr.poll()); pr.kill()
    with open(OUT, "a") as f: f.write(json.dumps(dict(summary=dict(name=NAME, mode=MODE, agents=N, ctx=CTX, share=SHARE, failed="worker not ready (startup/OOM)", rc=pr.poll()))) + "\n")
    sys.exit(1)
rid_c = [0]
def call(op, **kw):
    with lock: rid_c[0] += 1; rid = rid_c[0]; ev[rid] = queue.Queue()
    t_send = time.time(); pr.stdin.write(json.dumps(dict(op=op, request_id=rid, **kw)) + "\n"); pr.stdin.flush()
    text, t_first = [], None
    while True:
        try: t, m = ev[rid].get(timeout=5)
        except queue.Empty:
            if pr.poll() is not None: return dict(text="", msg=dict(error="worker died rc=%s" % pr.returncode), ttft=None, total=time.time() - t_send, t_send=t_send)
            if time.time() - t_send > 2400: return dict(text="", msg=dict(error="timeout"), ttft=None, total=time.time() - t_send, t_send=t_send)
            continue
        if "token" in m:
            if t_first is None: t_first = t
            text.append(m["token"])
        elif m.get("done") or "error" in m or m.get("cancelled") is not None or "opened" in m or "closed" in m or "reset" in m:
            return dict(text="".join(text), msg=m, ttft=(t_first - t_send) if t_first else None, total=t - t_send, t_send=t_send)
rows = []; rlock = threading.Lock(); T0 = time.time()
if MODE == "shared" and n_sh > 0:
    s = call("generate", session_id="seed", prompt=shared, max_new_tokens=1, temperature=1.0, top_p=0.95, top_k=64, seed=1); call("close", session_id="seed")
    rows.append(dict(agent=-1, turn=-1, **{k: s["msg"].get(k) for k in ("prompt_tokens", "reused_prompt_tokens", "prefilled_prompt_tokens", "prefill_ms")}, total=s["total"], ttft=s["ttft"]))
T_start = time.time()
def agent(a):
    hist = shared + uniq(a) + "\n\nQuestion " + str(a) + ": " + QS[a % len(QS)] + "\nAnswer:"
    for t in range(TURNS):
        r = call("generate", session_id=f"a{a}", prompt=hist, max_new_tokens=NEW, temperature=1.0, top_p=0.95, top_k=64, seed=1000 * a + t + int(X.get("SEEDOFF", "0")))
        m = r["msg"]
        with rlock: rows.append(dict(agent=a, turn=t, t_end=time.time() - T_start, total=r["total"], ttft=r["ttft"], **{k: m.get(k) for k in ("prompt_tokens", "completion_tokens", "reused_prompt_tokens", "prefilled_prompt_tokens", "prefill_ms", "decode_ms", "finish_reason", "error")}))
        if "error" in m: break
        hist += r["text"] + "\n[tool result] " + POOL[300000 + a * 5000 + t * 700:300000 + a * 5000 + t * 700 + 700] + "\nQuestion " + str(a) + " (follow-up " + str(t + 1) + "): " + QS[(a + t + 1) % len(QS)] + "\nAnswer:"
    call("close", session_id=f"a{a}")
ths = [threading.Thread(target=agent, args=(a,)) for a in range(N)]
[t.start() for t in ths]; [t.join() for t in ths]
wall = time.time() - T_start; alive[0] = False
try: pr.stdin.close()
except Exception: pass
time.sleep(1); pr.terminate(); pr.wait(30)
ag = [r for r in rows if r["agent"] >= 0]; toks = sum(r["completion_tokens"] or 0 for r in ag); errs = sum(1 for r in ag if r.get("error"))
pt = sum(r["prompt_tokens"] or 0 for r in ag); ru = sum(r["reused_prompt_tokens"] or 0 for r in ag)
def pc(v, p): v = sorted(v); return v[min(len(v) - 1, int(p / 100 * (len(v) - 1)))] if v else None
tt = [r["ttft"] for r in ag if r["ttft"] is not None]
seed = [r for r in rows if r["agent"] == -1]
summ = dict(name=NAME, mode=MODE, agents=N, ctx=CTX, share=SHARE, turns=TURNS, new=NEW, wall_s=wall, completion_tokens=toks, agg_tok_s=toks / wall, per_agent_tok_s=toks / wall / N, errors=errs, peak_vram_mib=peak[0] >> 20,
            prompt_tokens=pt, reused_prompt_tokens=ru, reuse_ratio=ru / max(pt, 1), ttft_p50=pc(tt, 50), ttft_p95=pc(tt, 95), ttft_p99=pc(tt, 99), task_time_mean=sum(max(r["t_end"] for r in ag if r["agent"] == a) for a in range(N)) / N,
            seed_prefill_s=seed[0]["total"] if seed else 0, window_slots=slots, dflash=X.get("DFLASH", "0"), max_active=N)
with open(OUT, "a") as f: f.write(json.dumps(dict(summary=summ, rows=rows, series=series[::4])) + "\n")
print(json.dumps(summ))
