#!/usr/bin/env python3
"""Copy-lookup benchmark, one resident process per arm: code-editing requests (a source file + 'rewrite it with change X, output the whole file') and
normal-generation requests, official sampling (T=1.0 top_p 0.95 top_k 64), probabilistic DFlash draft (n_draft 7). Reports decode tok/s per request.
usage: copy_bench.py <work dir> <out.jsonl> <arm name> <reps> [KEY=VAL env ...]  (arm env e.g. DFLASH_COPY=1)"""
import json, os, re, subprocess, sys
W, out, arm, reps = sys.argv[1:5]; extra = dict(a.split("=", 1) for a in sys.argv[5:]); reps = int(reps)
R = f"{W}/b7/examples/models/muse-glimmer-batching/muse_glimmer_batching_runner"; BD = f"{W}/b7/executorch/backends/native/runtime/engine/ggml/ggml/backends"
TOK = os.path.expanduser("~/xemuseglimmer/muse-inference/tokenizers/glimmer_1_5/tokenizer.json"); SRC = os.path.expanduser("~/xemuseglimmer/muse-inference/packaging/xpu")
d = f"{W}/r3/copyb/{arm}"; os.makedirs(d, exist_ok=True)
edits = [("w4a8_quality.py", "Rename the variable `kl` to `kld` everywhere"), ("dist_stats.py", "Add a docstring to every function"), ("tool_stats.py", "Add type hints to every function"),
         ("bline_plots.py", "Replace single quotes by double quotes where possible"), ("q4k_scan.py", "Wrap lines longer than 100 characters")]
kinds, files = [], []
for rep in range(reps):
    for fn, ins in edits:
        src = open(f"{SRC}/{fn}").read()[:7000]; f = f"{d}/e{rep}_{fn}.txt"
        open(f, "w").write(f"Here is a Python file.\n\n```python\n{src}\n```\n\n{ins} and output the complete modified file in one code block.\n"); files.append(f); kinds.append("edit")
    for i in range(4):
        f = f"{d}/n{rep}_{i}.txt"; open(f, "w").write(open(f"{W}/r3/qe/prose{i}.txt").read()[:1500] + "\n\nContinue this text at length."); files.append(f); kinds.append("prose")
first, rest = files[0], files[1:]
env = dict(os.environ, PROMPT_FILE=first, MUSE_WARMUP="1", MUSE_PROMPT_LIST=":".join(rest), MUSE_LIST_PRINT="1", DFLASH_SAMPLE_DRAFT="1", DFLASH_SEED="5"); env.update(extra)
cmd = [R, "-backend", "native", "-backend_dir", BD, "-pte", f"{W}/model/native-int4/model.ptn", "-tokenizer", TOK, "-native_device", "sycl:1", "-max_session_tokens", "4096",
       "-max_new_tokens", "400", "-temperature", "1.0", "-top_p", "0.95", "-top_k", "64", "-dflash", "-dflash_draft", f"{W}/model/native-int4/dflash2.ptn", "-dflash_n_draft", "7", "-dflash_stats", "-prompt", "x"]
p = subprocess.run(cmd, env=env, capture_output=True, text=True); err = p.stderr
lst = re.findall(r"\[list (\d+)\] prompt_tokens=(\d+) prefill_ms=([\d.]+) completion_tokens=(\d+) decode_ms=([\d.]+)", err)
with open(out, "a") as f:
    for (k, pt, ms, ct, dm), kind in zip(lst, kinds[1:]):
        f.write(json.dumps(dict(arm=arm, kind=kind, idx=int(k), prompt_tokens=int(pt), prefill_ms=float(ms), completion_tokens=int(ct), decode_ms=float(dm), tok_s=int(ct) / float(dm) * 1000 if float(dm) > 0 else 0)) + "\n")
stat = re.findall(r"speculative stats:[^\n]*", err)
if stat: open(out + ".stats", "a").write(arm + " " + stat[-1] + "\n")
print(arm, "requests", len(lst), "of", len(rest)); 
if not lst: print(err[-800:])
