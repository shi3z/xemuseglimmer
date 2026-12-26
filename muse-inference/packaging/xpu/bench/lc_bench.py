#!/usr/bin/env python3
"""Long-context DFlash benchmark under the official sampling (T=1, top-p .95, top-k 64): per context length and mode (delta | rs) and rep:
decode tok/s, committed tokens per verify, acceptance, verify/propose ms, TTFT (prefill ms), peak VRAM (drm fdinfo sampling). One JSON line per run.
usage: lc_bench.py <work dir> <out.jsonl> <ctx list e.g. 8k,16k,30k,32k,60k> <modes delta,rs> <reps> [n_draft=7] [n_new=128]"""
import glob, json, os, re, subprocess, sys, threading, time
W, out, ctxs, modes, reps = sys.argv[1:6]; nd = sys.argv[6] if len(sys.argv) > 6 else "7"; nnew = sys.argv[7] if len(sys.argv) > 7 else "128"
R = f"{W}/b7/examples/models/muse-glimmer-batching/muse_glimmer_batching_runner"; BD = f"{W}/b7/executorch/backends/native/runtime/engine/ggml/ggml/backends"
TOK = os.path.expanduser("~/xemuseglimmer/muse-inference/tokenizers/glimmer_1_5/tokenizer.json"); MS = {"8k": 9984, "16k": 18432, "30k": 30208, "32k": 34304, "60k": 62720, "64k": 67584, "80k": 83968, "96k": 100352, "128k": 131584}
CHUNK = {"60k": "512", "64k": "512", "80k": "512", "96k": "512", "128k": "512"}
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
f = open(out, "a")
for ctx in ctxs.split(","):
    for rep in range(int(reps)):
        for mode in modes.split(","):
            base, _, rest = mode.partition(":"); nd_m = rest.split("+")[0] if rest else nd; adaptive = "ad" in rest.split("+")[1:]
            cmd = [R, "-backend", "native", "-backend_dir", BD, "-pte", f"{W}/model/native-int4/model.ptn", "-tokenizer", TOK, "-native_device", "sycl:1", "-max_session_tokens", str(MS[ctx]),
                   "-max_new_tokens", nnew, "-temperature", "1.0", "-top_p", "0.95", "-top_k", "64"] + ([] if base == "plain" else ["-dflash", "-dflash_draft", f"{W}/model/native-int4/dflash2.ptn", "-dflash_n_draft", nd_m, "-dflash_stats"]) + ["-prompt", "x"]
            env = dict(os.environ, PROMPT_FILE=f"{W}/r3/inc/A{ctx}.txt", MUSE_WARMUP="1", MUSE_MAX_STEP_TOKENS=CHUNK.get(ctx, "2048"), SPEC_TIMING="1", DFLASH_SEED=str(1000 + rep),
                       GGML_SYCL_MKL_FA_LOWGQA_MIN_Q=os.environ.get("GGML_SYCL_MKL_FA_LOWGQA_MIN_Q", "64"), DFLASH_SAMPLE_DRAFT="1" if base == "rs" else "0")
            env.update(dict(a.split("=", 1) for a in os.environ.get("LC_ENV", "").split()))
            if adaptive: env["DFLASH_ADAPTIVE"] = "1"
            else: env.pop("DFLASH_ADAPTIVE", None)
            p = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True); err = []
            th = threading.Thread(target=lambda: err.append(p.stderr.read())); th.start(); peak = 0
            while p.poll() is None: peak = max(peak, vram(p.pid)); time.sleep(0.1)
            th.join(); o = err[0]; st = re.search(r"prompt_tokens=(\d+) prefill_ms=([\d.]+) completion_tokens=(\d+) decode_ms=([\d.]+) decode_tok_s=([\d.]+)", o)
            r = dict(ctx=ctx, mode=mode, rep=rep, n_draft=int(nd_m), adaptive=adaptive, vram_peak_mib=peak / 2**20, chunk=CHUNK.get(ctx, "2048"))
            if st:
                s1 = re.search(r"session 1 \w+ proposed (\d+) accepted (\d+) verifies (\d+)", o); ph = re.search(r"spec phase ms/verify: groups \d+ verify ([\d.]+) accept\+commit ([\d.]+) on_accept [\d.]+ propose ([\d.]+)", o)
                r.update(prompt_tokens=int(st[1]), ttft_ms=float(st[2]), tokens=int(st[3]), decode_ms=float(st[4]), tok_s=float(st[5]))
                if s1: r.update(proposed=int(s1[1]), accepted=int(s1[2]), verifies=int(s1[3]), tok_per_verify=int(st[3]) / max(1, int(s1[3])), accept_rate=int(s1[2]) / max(1, int(s1[1])))
                if ph: r.update(verify_ms=float(ph[1]), accept_commit_ms=float(ph[2]), propose_ms=float(ph[3]))
            kvt = re.findall(r"next_bytes=([\d.]+) MiB", o)
            if kvt: r["kv_alloc_mib"] = max(float(x) for x in kvt); r["kv_reserve_lines"] = [float(x) for x in kvt][-6:]
            ka = re.search(r"\[kv_active\] peak global cells (\d+), peak windowed slots in use (\d+) of (\d+)", o)
            if ka: r.update(kv_global_cells=int(ka[1]), kv_window_slots_used=int(ka[2]), kv_window_slots=int(ka[3]))
            if not st: r["error"] = o[-300:]
            f.write(json.dumps(r) + "\n"); f.flush(); print(r, flush=True)
