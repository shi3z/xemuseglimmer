#!/usr/bin/env python3
"""Regression for -prefix_cache_entries: greedy outputs must be identical with the cache off (0) and on (8); with the cache on, a repeated prefix must be reused.
usage: pfx_regress.py <work> <out.json>"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import agent_broker as B
W, OUT = sys.argv[1:3]
POOL = open(f"{W}/r3/inc/A60k.txt", errors="replace").read(); base = POOL[:int(6000 * 4.3)]
QS = ["\n\nQuestion: List three facts stated in the text above.", "\n\nQuestion: Which person or place is mentioned first?", "\n\nQuestion: Summarise the text in one sentence."]
TOK = os.path.expanduser("~/xemuseglimmer/muse-inference/tokenizers/glimmer_1_5/tokenizer.json"); BD = f"{W}/b7/executorch/backends/native/runtime/engine/ggml/ggml/backends"; R = f"{W}/b7/examples/models/muse-glimmer-batching/muse_glimmer_batching_worker"
res = {}
for entries in (0, 8):
    env = dict(os.environ, MUSE_MAX_STEP_TOKENS="512", MUSE_WARMUP="0", KV_PREALLOC="auto")
    cmd = [R, "-backend", "native", "-backend_dir", BD, "-pte", f"{W}/model/native-int4/model.ptn", "-tokenizer", TOK, "-native_device", "sycl:1", "-max_session_tokens", "9000", "-max_sessions", "4", "-max_decode_sequences", "2", "-max_inflight_requests", "6", "-prefix_cache_entries", str(entries)]
    if entries: cmd += ["-prefix_checkpoint_prompt_end", "every", "-prefix_capture_slots", "2"]
    w = B.Worker(cmd, env, open(f"{W}/r3/pfx_{entries}.err", "w")); w.ready.wait(900); outs = []
    for i, q in enumerate(QS):
        r = w.generate(f"s{i}", base + q, 40, temperature=0.0, top_p=1.0, top_k=0); d = r["done"]
        outs.append(dict(text=r["text"], prompt=d.get("prompt_tokens"), reused=d.get("reused_prompt_tokens"), prefilled=d.get("prefilled_prompt_tokens")))
    res[entries] = outs; w.pr.stdin.close(); time.sleep(1); w.pr.terminate(); time.sleep(3)
same = [a["text"] == b["text"] for a, b in zip(res[0], res[8])]; reused = [o["reused"] for o in res[8]]
out = dict(identical_text=same, reused_tokens_cache8=reused, reused_tokens_cache0=[o["reused"] for o in res[0]], texts_nonempty=all(o["text"] for o in res[0] + res[8]), detail=res)
json.dump(out, open(OUT, "w"), indent=1); print("identical", same, "reused(cache8)", reused, "reused(cache0)", out["reused_tokens_cache0"])
