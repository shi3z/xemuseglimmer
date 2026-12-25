#!/usr/bin/env python3
"""Incremental-prefill benchmark in ONE resident process per arm (prefix cache ON): request 0 prefills the base context; each further request is
base + a fresh piece of text of ~n tokens (different pieces diverge right after the base), so its prefill covers only the n new tokens (checked via
the cache-hit line). Records per-request prefill_ms (= TTFT of the incremental turn), prompt tokens, completion decode.
usage: inc_bench.py <work dir> <out.jsonl> <base prompt file> <n list e.g. 16,64,256> <arm name> <reps> [KEY=VAL env ...]"""
import json, os, re, subprocess, sys
W, out, base, ns, arm, reps = sys.argv[1:7]; extra = dict(a.split("=", 1) for a in sys.argv[7:]); ns = [int(x) for x in ns.split(",")]; reps = int(reps)
R = f"{W}/b7/examples/models/muse-glimmer-batching/muse_glimmer_batching_runner"; BD = f"{W}/b7/executorch/backends/native/runtime/engine/ggml/ggml/backends"
TOK = os.path.expanduser("~/xemuseglimmer/muse-inference/tokenizers/glimmer_1_5/tokenizer.json")
pool = open(f"{W}/r3/inc/A60k.txt").read(); basetxt = open(base).read(); d = f"{W}/r3/incb/{arm}"; os.makedirs(d, exist_ok=True)
CPT = 3.9  # characters per token of this corpus (checked against prompt_tokens below)
files, meta = [], []
for rep in range(reps):
    for n in ns:
        off = 1000 + (rep * len(ns) + ns.index(n)) * 6000; piece = pool[off:off + int(n * CPT)]
        f = f"{d}/r{rep}_n{n}.txt"; open(f, "w").write(basetxt + "\n" + piece); files.append(f); meta.append((rep, n))
first = f"{d}/base.txt"; open(first, "w").write(basetxt)
env = dict(os.environ, PROMPT_FILE=first, MUSE_WARMUP="1", MUSE_PROMPT_LIST=":".join(files), MUSE_LIST_PRINT="1", DFLASH_SAMPLE_DRAFT="1" if "DFLASH" in extra.get("ARMTYPE", "") else "0"); env.update({k: v for k, v in extra.items() if k not in ("SESS", "ARMTYPE", "NEW")})
cmd = [R, "-backend", "native", "-backend_dir", BD, "-pte", f"{W}/model/native-int4/model.ptn", "-tokenizer", TOK, "-native_device", "sycl:1", "-max_session_tokens", extra.get("SESS", "12288"),
       "-max_new_tokens", extra.get("NEW", "24"), "-temperature", "1.0", "-top_p", "0.95", "-top_k", "64", "-prefix_cache_entries", "3", "-prefix_checkpoint_prompt_end", "every", "-prefix_capture_slots", "2", "-prompt", "x"]
if "DFLASH" in extra.get("ARMTYPE", ""): cmd += ["-dflash", "-dflash_draft", f"{W}/model/native-int4/dflash2.ptn", "-dflash_n_draft", "7", "-dflash_stats"]
p = subprocess.run(cmd, env=env, capture_output=True, text=True); err = p.stderr
lst = re.findall(r"\[list (\d+)\] prompt_tokens=(\d+) prefill_ms=([\d.]+) completion_tokens=(\d+)(?: decode_ms=([\d.]+))?", err)
hit = re.findall(r"prefix[^\n]*(?:hit|restored|reused)[^\n]*", err)
with open(out, "a") as f:
    for (k, pt, ms, ct, dm), (rep, n) in zip(lst, meta):
        f.write(json.dumps(dict(arm=arm, rep=rep, n_req=n, idx=int(k), prompt_tokens=int(pt), prefill_ms=float(ms), completion_tokens=int(ct), decode_ms=float(dm or 0))) + "\n")
if not lst: print(err[-700:])
print(arm, "requests", len(lst), "of", len(files), "| cache lines:", hit[:2])
