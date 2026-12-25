#!/usr/bin/env python3
"""MIN_Q validation: per context length, plain greedy (reference, 1-row decode never uses the MKL pipeline) vs DFlash verify with
GGML_SYCL_MKL_FA_MIN_Q = 32 (stock) and 8. Records decode tok/s, verify forward ms, TTFT (prefill_ms, warm), peak VRAM, and
teacher-forced logit error of the verify rows vs the plain rows (compare_logits.py output, identical-prefix rows only).
usage: minq_validate.py <work dir> <out.jsonl> <ctx list e.g. 8k,16k> [minq list 32,8] [n_new=96]
Needs r3/inc/A<ctx>.txt prompts, the dump-capable runner (LOGIT_DUMP, SPEC_TIMING, PROMPT_FILE, MUSE_WARMUP) and ~0.3 GB free disk per dump."""
import glob, json, os, re, subprocess, sys, threading, time
W, out, ctxs = sys.argv[1:4]; minqs = (sys.argv[4] if len(sys.argv) > 4 else "32,8").split(","); nnew = sys.argv[5] if len(sys.argv) > 5 else "96"
R = f"{W}/b7/examples/models/muse-glimmer-batching/muse_glimmer_batching_runner"; BD = f"{W}/b7/executorch/backends/native/runtime/engine/ggml/ggml/backends"
TOK = os.path.expanduser("~/xemuseglimmer/muse-inference/tokenizers/glimmer_1_5/tokenizer.json"); CMP = os.path.dirname(os.path.abspath(__file__)) + "/../compare_logits.py"
MS = {"30k": 30208, "8k": 9984, "16k": 18432, "32k": 34304, "60k": 62720}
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
def run(ctx, mode, minq, dump):
    cmd = [R, "-backend", "native", "-backend_dir", BD, "-pte", f"{W}/model/native-int4/model.ptn", "-tokenizer", TOK, "-native_device", "sycl:1",
           "-max_session_tokens", str(MS[ctx]), "-max_new_tokens", nnew, "-temperature", "0", "-prompt", "x"]
    if mode == "dflash": cmd += ["-dflash", "-dflash_draft", f"{W}/model/native-int4/dflash2.ptn", "-dflash_n_draft", os.environ.get("NDRAFT", "15")]
    env = dict(os.environ, PROMPT_FILE=f"{W}/r3/inc/A{ctx}.txt", MUSE_WARMUP="1", MUSE_MAX_STEP_TOKENS="2048", SPEC_TIMING="1", LOGIT_DUMP=dump, GGML_SYCL_MKL_FA_MIN_Q=str(minq))
    p = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True); err = []
    th = threading.Thread(target=lambda: err.append(p.stderr.read())); th.start(); peak = 0
    while p.poll() is None: peak = max(peak, vram(p.pid)); time.sleep(0.05)
    th.join(); o = err[0]; st = re.search(r"prompt_tokens=(\d+) prefill_ms=([\d.]+) completion_tokens=(\d+) decode_ms=([\d.]+) decode_tok_s=([\d.]+)", o)
    v = re.search(r"verify: n (\d+) .*?forward\(issue\+sync\?\) ([\d.]+)", o)
    if not st: return dict(error=o[-300:])
    return dict(prompt_tokens=int(st[1]), ttft_ms=float(st[2]), tokens=int(st[3]), decode_ms=float(st[4]), tok_s=float(st[5]), vram_peak_mib=peak / 2**20,
                verifies=int(v[1]) if v else 0, verify_forward_ms=float(v[2]) if v else 0)
f = open(out, "a")
for ctx in ctxs.split(","):
    d = f"{W}/r3/mq_{ctx}"
    r = run(ctx, "plain", 32, d + "_plain.bin"); r.update(ctx=ctx, mode="plain", minq=32); f.write(json.dumps(r) + "\n"); f.flush(); print(r, flush=True)
    for mq in minqs:
        r = run(ctx, "dflash", mq, f"{d}_df{mq}.bin"); r.update(ctx=ctx, mode="dflash", minq=int(mq))
        c = subprocess.run(["python3", "-I", CMP, d + "_plain.bin", f"{d}_df{mq}.bin"], capture_output=True, text=True); r["compare"] = c.stdout[-900:]
        f.write(json.dumps(r) + "\n"); f.flush(); print({k: v for k, v in r.items() if k != "compare"}, "\n", r["compare"], flush=True)
    if len(minqs) > 1:
        c = subprocess.run(["python3", "-I", CMP, d + "_plain.bin", f"{d}_df{minqs[0]}.bin", f"{d}_df{minqs[1]}.bin"], capture_output=True, text=True)
        f.write(json.dumps(dict(ctx=ctx, mode="df_vs_df", compare=c.stdout[-1500:])) + "\n"); f.flush(); print(c.stdout[-1500:], flush=True)
    for b in glob.glob(d + "_*.bin"): os.remove(b)
