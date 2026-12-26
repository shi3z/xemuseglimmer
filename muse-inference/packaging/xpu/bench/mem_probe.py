#!/usr/bin/env python3
"""Per-category device memory probe (Phase 3). One short run per configuration with MEM_PLAN=1: prints, for every K/V reservation of the target and the
draft cache, the K/V bytes, the compute-buffer peak and the device's free/total bytes (ggml_backend_dev_memory), plus the process's resident VRAM (drm
fdinfo). usage: mem_probe.py <work dir> <out.jsonl> <prompt file> <chunk> <slots|0> <max_session_tokens> [tag] [KEY=VAL ...]"""
import glob, json, os, re, subprocess, sys, threading, time
W, out, pf, chunk, slots, sess = sys.argv[1:7]; tag = sys.argv[7] if len(sys.argv) > 7 else ""; extra = dict(a.split("=", 1) for a in sys.argv[8:])
R = f"{W}/b7/examples/models/muse-glimmer-batching/muse_glimmer_batching_runner"; BD = f"{W}/b7/executorch/backends/native/runtime/engine/ggml/ggml/backends"
TOK = os.path.expanduser("~/xemuseglimmer/muse-inference/tokenizers/glimmer_1_5/tokenizer.json")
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
cmd = [R, "-backend", "native", "-backend_dir", BD, "-pte", f"{W}/model/native-int4/model.ptn", "-tokenizer", TOK, "-native_device", "sycl:1", "-max_session_tokens", sess, "-max_new_tokens", "8",
       "-temperature", "1.0", "-top_p", "0.95", "-top_k", "64", "-dflash", "-dflash_draft", f"{W}/model/native-int4/dflash2.ptn", "-dflash_n_draft", extra.get("ND", "7"), "-prompt", "x"]
env = dict(os.environ, PROMPT_FILE=pf, MUSE_WARMUP="0", MUSE_MAX_STEP_TOKENS=chunk, KV_WIN_SLOTS=slots, MEM_PLAN="1", DFLASH_SAMPLE_DRAFT="1")
env.update({k: v for k, v in extra.items() if k != "ND"})
p = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True); err = []
th = threading.Thread(target=lambda: err.append(p.stderr.read())); th.start(); peak = 0; idle = 0
while p.poll() is None:
    v = vram(p.pid); peak = max(peak, v)
    time.sleep(0.2)
th.join(); o = err[0]
mp = [dict(zip(("rows", "kv", "compute", "free", "total"), map(float, m))) for m in re.findall(r"\[mem_plan\] kv_rows=(\d+) kv_MiB=([\d.]+) compute_peak_MiB=([\d.]+) device_free_MiB=([\d.]+) device_total_MiB=([\d.]+)", o)]
done = re.search(r"prompt_tokens=(\d+)", o); ok = "[stats]" in o
open(out, "a").write(json.dumps(dict(tag=tag, prompt=os.path.basename(pf), chunk=int(chunk), slots=int(slots), sess=int(sess), ok=ok, prompt_tokens=int(done[1]) if done else 0, peak_mib=peak / 2**20, mem_plan=mp,
                                      error=("" if ok else o[-300:]))) + "\n")
print(tag, "ok" if ok else "FAIL", "peak %.0f MiB" % (peak / 2**20), "plans", len(mp))
