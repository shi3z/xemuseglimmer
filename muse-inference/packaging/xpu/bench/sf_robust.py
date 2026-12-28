#!/usr/bin/env python3
"""Runtime-native single-flight robustness (Round 11 Phase 4): ownership transfer on owner cancel, timeout release, normal release; every follower's GREEDY output must equal the reference run (feature off).
usage: sf_robust.py <work> <out.json>   (the worker is started three times with different env)"""
import json, os, queue, subprocess, sys, threading, time
W, OUT = sys.argv[1:3]
POOL = open(f"{W}/r3/inc/A60k.txt", errors="replace").read(); base = POOL[:int(7000 * 4.3)]
QS = ["\n\nQuestion: List three facts stated in the text above.", "\n\nQuestion: Which person or place is mentioned first?", "\n\nQuestion: Summarise the text in one sentence.", "\n\nQuestion: Name one tool mentioned."]
TOK = os.path.expanduser("~/xemuseglimmer/muse-inference/tokenizers/glimmer_1_5/tokenizer.json"); BD = f"{W}/b7/executorch/backends/native/runtime/engine/ggml/ggml/backends"; R = f"{W}/b7/examples/models/muse-glimmer-batching/muse_glimmer_batching_worker"
def start(extra_env, tag):
    env = dict(os.environ, MUSE_MAX_STEP_TOKENS="512", MUSE_WARMUP="0", KV_PREALLOC="auto", **extra_env)
    cmd = [R, "-backend", "native", "-backend_dir", BD, "-pte", f"{W}/model/native-int4/model.ptn", "-tokenizer", TOK, "-native_device", "sycl:1", "-max_session_tokens", "9500", "-max_sessions", "8", "-max_decode_sequences", "4", "-max_inflight_requests", "10", "-prefix_cache_entries", "4", "-prefix_checkpoint_prompt_end", "every", "-prefix_capture_slots", "2"]
    pr = subprocess.Popen(cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(f"{W}/r3/sfr_{tag}.err", "w"), text=True, bufsize=1)
    ev = {}; lock = threading.Lock(); ready = threading.Event()
    def rd():
        for ln in pr.stdout:
            try: m = json.loads(ln)
            except Exception: continue
            if m.get("ready"): ready.set(); continue
            with lock: q = ev.get(m.get("request_id"))
            if q is not None: q.put(m)
    threading.Thread(target=rd, daemon=True).start(); ready.wait(900); return pr, ev, lock
class W_:
    def __init__(s, tag, env): s.pr, s.ev, s.lock = start(env, tag); s.rid = 0
    def send(s, **kw):
        with s.lock: s.rid += 1; rid = s.rid; s.ev[rid] = queue.Queue()
        s.pr.stdin.write(json.dumps(dict(request_id=rid, **kw)) + "\n"); s.pr.stdin.flush(); return rid
    def gen(s, sid, prompt, n=40): return s.send(op="generate", session_id=sid, prompt=prompt, max_new_tokens=n, temperature=0.0, top_p=1.0, top_k=0, stop=["<|eot|>"])
    def wait(s, rid, timeout=900):
        toks = []; t0 = time.time()
        while True:
            m = s.ev[rid].get(timeout=timeout)
            if "token" in m: toks.append(m["token"])
            elif m.get("done") or "error" in m: return "".join(toks), m
    def close(s): s.pr.stdin.close(); time.sleep(1); s.pr.terminate(); time.sleep(3)
SC = os.environ.get("SCEN", "all"); res = {}
# reference (feature off), sequential
w = W_("ref", {}); ref = []
for i, q in enumerate(QS): rid = w.gen(f"r{i}", base + q); ref.append(w.wait(rid)[0]); w.send(op="close", session_id=f"r{i}")
w.close(); res["reference_nonempty"] = all(ref)
def burst(tag, env, cancel_owner=False):
    w = W_(tag, env); rids = [w.gen(f"a{i}", base + q) for i, q in enumerate(QS)]
    if cancel_owner: time.sleep(2.0); w.send(op="cancel", target_request_id=rids[0])
    outs = {}; t0 = time.time()
    for i, rid in enumerate(rids): outs[i] = w.wait(rid)
    wall = time.time() - t0; w.close(); return outs, wall
if SC in ("all", "normal"):
  o, wall = burst("normal", dict(SERVING_SF_TOKENS="1000", SERVING_SF_LOG="1"));   res["normal"] = dict(wall_s=round(wall, 1), identical=[o[i][0] == ref[i] for i in range(4)], reused=[o[i][1].get("reused_prompt_tokens") for i in range(4)])
# B: owner cancelled during its prefill -> ownership transfer
if SC in ("all", "cancel"):
  o, wall = burst("cancel", dict(SERVING_SF_TOKENS="1000", SERVING_SF_LOG="1"), cancel_owner=True)
  res["texts_cancel"] = {i: [o[i][0], ref[i]] for i in range(1, 4)}; res["owner_cancel"] = dict(wall_s=round(wall, 1), owner_done=str(o[0][1])[:120], followers_identical=[o[i][0] == ref[i] for i in range(1, 4)], reused=[o[i][1].get("reused_prompt_tokens") for i in range(1, 4)])
if SC in ("all", "timeout"):
  o, wall = burst("timeout", dict(SERVING_SF_TOKENS="1000", SERVING_SF_LOG="1", SERVING_SF_TIMEOUT_MS="2000")); res["timeout"] = dict(wall_s=round(wall, 1), identical=[o[i][0] == ref[i] for i in range(4)], reused=[o[i][1].get("reused_prompt_tokens") for i in range(4)])
for t in [x for x in ("normal", "cancel", "timeout") if SC in ("all", x)]: res[t + "_log_counts"] = {k: sum(1 for l in open(f"{W}/r3/sfr_{t}.err", errors="replace") if f"[single_flight] {k}" in l) for k in ("own", "park", "release", "transfer", "timeout")}
json.dump(res, open(OUT, "w"), indent=1); print(json.dumps(res, indent=1))
