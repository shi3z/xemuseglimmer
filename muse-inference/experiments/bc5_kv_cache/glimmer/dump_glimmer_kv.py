#!/usr/bin/env python3
"""Dump real Muse-Glimmer-1.5-30B K/V (post-RoPE, as stored in the engine's cache) using the env-gated KV_DUMP patch (glimmer/0001-kv-dump.diff).
usage: dump_glimmer_kv.py <work=/data/xe2work> <outdir> [prompt_tokens_approx=3000]
Stores one long prompt in a session, then touches <outdir>/go and sends a 1-token continuation; the worker dumps at the end of that execute()."""
import json, os, queue, subprocess, sys, threading, time
W, OUT = sys.argv[1:3]; NT = int(sys.argv[3]) if len(sys.argv) > 3 else 3000
os.makedirs(OUT, exist_ok=True)
text = open(f"{W}/r3/inc/A60k.txt", errors="replace").read()[:int(NT * 4.3)]
TOK = os.path.expanduser("~/xemuseglimmer/muse-inference/tokenizers/glimmer_1_5/tokenizer.json"); BD = f"{W}/b7/executorch/backends/native/runtime/engine/ggml/ggml/backends"; R = f"{W}/b7/examples/models/muse-glimmer-batching/muse_glimmer_batching_worker"
env = dict(os.environ, MUSE_MAX_STEP_TOKENS="512", MUSE_WARMUP="0", KV_PREALLOC="auto", KV_DUMP_DIR=OUT, KV_DUMP_ROWS=str(NT + 200), KV_DUMP_MAX_MB="1500")
cmd = [R, "-backend", "native", "-backend_dir", BD, "-pte", f"{W}/model/native-int4/model.ptn", "-tokenizer", TOK, "-native_device", "sycl:1", "-max_session_tokens", "6000", "-max_sessions", "2", "-max_decode_sequences", "1", "-max_inflight_requests", "2", "-prefix_cache_entries", "0"]
pr = subprocess.Popen(cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(f"{OUT}/worker.err", "w"), text=True, bufsize=1)
ev = {}; lock = threading.Lock(); ready = threading.Event()
def rd():
    for ln in pr.stdout:
        try: m = json.loads(ln)
        except Exception: continue
        if m.get("ready"): ready.set(); continue
        with lock: q = ev.get(m.get("request_id"))
        if q is not None: q.put(m)
threading.Thread(target=rd, daemon=True).start(); ready.wait(600)
def gen(rid, prompt, n):
    ev[rid] = queue.Queue(); pr.stdin.write(json.dumps(dict(op="generate", request_id=rid, session_id="kv", prompt=prompt, max_new_tokens=n, temperature=0.0)) + "\n"); pr.stdin.flush()
    while True:
        m = ev[rid].get(timeout=1800)
        if m.get("done") or "error" in m: return m
d1 = gen(1, text, 2); print("prefill done", {k: d1.get(k) for k in ("prompt_tokens", "completion_tokens", "prefilled_prompt_tokens")}, flush=True)
open(f"{OUT}/go", "w").close()
d2 = gen(2, " Continue.", 1); print("dump step done", {k: d2.get(k) for k in ("prompt_tokens", "completion_tokens")}, flush=True)
time.sleep(5); pr.stdin.write(json.dumps(dict(op="close", request_id=3, session_id="kv")) + "\n"); pr.stdin.flush(); time.sleep(2); pr.terminate()
json.dump({"prompt_tokens_first": d1.get("prompt_tokens")}, open(f"{OUT}/meta.json", "w"))
