#!/usr/bin/env python3
"""Copy-lookup benchmark v2 (resident process per arm and seed, official sampling, probabilistic DFlash n_draft 7, prefix cache ON so later requests on a file restore it).
Tasks (each repeated REPS times on different files): partial code edit, JSON edit, whole-file rewrite, refactor, long-tool-output reuse, plus normal prose generation.
usage: copy_bench2.py <work dir> <out.jsonl> <arm name> <seed> <reps> [KEY=VAL env ...]  (e.g. DFLASH_COPY=1 DFLASH_COPY_SKIP=12)"""
import json, os, re, subprocess, sys
W, out, arm, seed, reps = sys.argv[1:6]; reps = int(reps); extra = dict(a.split("=", 1) for a in sys.argv[6:])
R = f"{W}/b7/examples/models/muse-glimmer-batching/muse_glimmer_batching_runner"; BD = f"{W}/b7/executorch/backends/native/runtime/engine/ggml/ggml/backends"
TOK = os.path.expanduser("~/xemuseglimmer/muse-inference/tokenizers/glimmer_1_5/tokenizer.json"); SRC = os.path.expanduser("~/xemuseglimmer/muse-inference")
d = f"{W}/r3/copyb2/{arm}_s{seed}"; os.makedirs(d, exist_ok=True)
pyfiles = ["packaging/xpu/w4a8_quality.py", "packaging/xpu/dist_stats.py", "packaging/xpu/tool_stats.py", "packaging/xpu/p2_run.py", "packaging/xpu/q4k_scan.py", "packaging/xpu/p2_sensitivity.py"]
jl = open(f"{SRC}/docs/data/xe2_w4a8_e2e/incremental_prefill_8k.jsonl").read().splitlines()
files, kinds = [], []
def add(kind, text):
    f = f"{d}/{len(files):03d}_{kind}.txt"; open(f, "w").write(text); files.append(f); kinds.append(kind)
for rep in range(reps):
    for i, fn in enumerate(pyfiles):
        src = open(f"{SRC}/{fn}").read()[:6500]; blk = f"Here is a Python file.\n\n```python\n{src}\n```\n\n"
        add("code_partial", blk + ["Change the default value of the first command-line argument handling so it prints a usage line when arguments are missing", "Add a --verbose flag that prints one extra progress line", "Rename the first function to a clearer name and update its callers"][(i + rep) % 3] + ". Output the complete modified file in one code block.\n")
        add("rewrite_all", blk + "Rewrite the whole file with a docstring on every function and consistent formatting. Output the complete file in one code block.\n")   # same prefix as code_partial: prefix-cache hit
        add("refactor", blk + "Refactor it: extract the repeated code into small helper functions without changing behaviour. Output the complete file in one code block.\n")
    js = "[" + ",".join(jl[rep * 12:rep * 12 + 12]) + "]"
    add("json_edit", f"Here is a JSON array.\n\n```json\n{js[:6500]}\n```\n\nChange every \"arm\" value to \"edited\" and add a field \"checked\": true to every object. Output the complete JSON.\n")
    log = "\n".join(f"[{1000 + k}] worker {k % 7}: step {k} done in {20 + (k * 37) % 90} ms; cache hit ratio {0.5 + (k % 5) / 10:.2f}" + (" ERROR: timeout while reading shard %d" % k if k % 9 == 0 else "") for k in range(110))
    add("tool_reuse", f"Tool output:\n{log}\n\nQuote verbatim every line that contains ERROR, then give the mean of the durations.\n")
    add("prose", open(f"{W}/r3/qe/prose{rep % 4}.txt").read()[:1500] + "\n\nContinue this text at length.")
first, rest = files[0], files[1:]
env = dict(os.environ, PROMPT_FILE=first, MUSE_WARMUP="1", MUSE_PROMPT_LIST=":".join(rest), MUSE_LIST_PRINT="1", DFLASH_SAMPLE_DRAFT="1", DFLASH_SEED=str(seed)); env.update(extra)
cmd = [R, "-backend", "native", "-backend_dir", BD, "-pte", f"{W}/model/native-int4/model.ptn", "-tokenizer", TOK, "-native_device", "sycl:1", "-max_session_tokens", "4096",
       "-max_new_tokens", "300", "-temperature", "1.0", "-top_p", "0.95", "-top_k", "64", "-prefix_cache_entries", "4", "-prefix_checkpoint_prompt_end", "every", "-prefix_capture_slots", "2",
       "-dflash", "-dflash_draft", f"{W}/model/native-int4/dflash2.ptn", "-dflash_n_draft", "7", "-dflash_stats", "-prompt", "x"]
p = subprocess.run(cmd, env=env, capture_output=True, text=True); err = p.stderr
lst = re.findall(r"\[list (\d+)\] prompt_tokens=(\d+) prefill_ms=([\d.]+) completion_tokens=(\d+) decode_ms=([\d.]+)", err)
with open(out, "a") as f:
    for (k, pt, ms, ct, dm), kind in zip(lst, kinds[1:]):
        f.write(json.dumps(dict(arm=arm, seed=int(seed), kind=kind, idx=int(k), prompt_tokens=int(pt), prefill_ms=float(ms), completion_tokens=int(ct), decode_ms=float(dm))) + "\n")
stat = re.findall(r"(?:speculative stats|copy lookup):[^\n]*", err)
if stat: open(out + ".stats", "a").write(f"{arm} seed{seed} " + " | ".join(stat[-2:]) + "\n")
print(arm, seed, "requests", len(lst), "of", len(rest))
if not lst: print(err[-600:])
