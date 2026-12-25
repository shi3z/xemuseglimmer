#!/usr/bin/env python3
"""Scripted-replay agent episodes in ONE resident process per (configuration, context size), official sampling, prefix cache ON.
An episode = T turns on a shared base context (8K..60K tokens of repository text). Turn k's prompt = turn k-1's prompt + a fixed scripted assistant reply
+ a new tool output of n_k tokens + the instruction to answer with one JSON tool call, so every turn hits the prefix cache of the previous one and pays
only the incremental prefill. Episode completion time = sum over turns of (prefill + decode); a turn succeeds when the generated text contains a parseable
JSON object with a "tool" key (episode success = all turns). Different episodes diverge right after the base.
usage: agent_bench.py <work dir> <out.jsonl> <ctx 8k|16k|32k|60k> <config name> <episodes> [KEY=VAL env ...]   (KEY ARMTYPE=DFLASH adds -dflash with the probabilistic draft; SESS=; NEW=)"""
import glob, json, os, re, subprocess, sys, threading, time
W, out, ctx, cname, neps = sys.argv[1:6]; neps = int(neps); extra = dict(a.split("=", 1) for a in sys.argv[6:])
R = f"{W}/b7/examples/models/muse-glimmer-batching/muse_glimmer_batching_runner"; BD = f"{W}/b7/executorch/backends/native/runtime/engine/ggml/ggml/backends"
TOK = os.path.expanduser("~/xemuseglimmer/muse-inference/tokenizers/glimmer_1_5/tokenizer.json")
pool = open(f"{W}/r3/inc/A60k.txt").read(); base = open(f"{W}/r3/inc/A{ctx}.txt").read(); d = f"{W}/r3/agentb/{cname}_{ctx}"; os.makedirs(d, exist_ok=True)
SIZES = [64, 256, 1024, 128, 512, 32]; CPT = 3.9
INSTR = "\n\n[assistant, answer with exactly one JSON tool call such as {\"tool\": \"read_file\", \"args\": {\"path\": \"...\"}}]\n"
REPLY = "{\"tool\": \"read_file\", \"args\": {\"path\": \"src/main.py\"}}"
files, meta = [], []
first = f"{d}/base.txt"; open(first, "w").write(base + INSTR)
for e in range(neps):
    prompt = base + INSTR
    for k, n in enumerate(SIZES):
        off = 2000 + (e * len(SIZES) + k) * 4500; piece = pool[off:off + int(n * CPT)]
        prompt = prompt + REPLY + "\n[tool output]\n" + piece + INSTR
        f = f"{d}/e{e}_t{k}.txt"; open(f, "w").write(prompt); files.append(f); meta.append((e, k, n))
env = dict(os.environ, PROMPT_FILE=first, MUSE_WARMUP="1", MUSE_PROMPT_LIST=":".join(files), MUSE_LIST_PRINT="1", DFLASH_SAMPLE_DRAFT="1" if "DFLASH" in extra.get("ARMTYPE", "") else "0", DFLASH_SEED="11")
env.update({k: v for k, v in extra.items() if k not in ("SESS", "ARMTYPE", "NEW", "CHUNK")}); env["MUSE_MAX_STEP_TOKENS"] = extra.get("CHUNK", "2048")
cmd = [R, "-backend", "native", "-backend_dir", BD, "-pte", f"{W}/model/native-int4/model.ptn", "-tokenizer", TOK, "-native_device", "sycl:1", "-max_session_tokens", extra.get("SESS", "20000"),
       "-max_new_tokens", extra.get("NEW", "96"), "-temperature", "1.0", "-top_p", "0.95", "-top_k", "64", "-prefix_cache_entries", "4", "-prefix_checkpoint_prompt_end", "every", "-prefix_capture_slots", "2", "-prompt", "x"]
if "DFLASH" in extra.get("ARMTYPE", ""): cmd += ["-dflash", "-dflash_draft", f"{W}/model/native-int4/dflash2.ptn", "-dflash_n_draft", "7", "-dflash_stats"]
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
t0 = time.time(); pr = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True); buf = []
th = threading.Thread(target=lambda: buf.append(pr.stderr.read())); th.start(); peakv = 0
while pr.poll() is None: peakv = max(peakv, vram(pr.pid)); time.sleep(0.2)
th.join(); err = buf[0]
lst = re.findall(r"\[list (\d+)\] prompt_tokens=(\d+) prefill_ms=([\d.]+) completion_tokens=(\d+) decode_ms=([\d.]+)", err); txt = dict(re.findall(r"\[listtext (\d+)\] \"(.*)\"$", err, re.M))
def valid(t):
    t = t.rstrip("\\")
    try: t = json.loads('"' + t + '"')
    except Exception: t = t.replace('\\"', '"')
    t = t.encode().decode("unicode_escape", errors="ignore") if "\\u" in t else t
    for m in re.finditer(r"\{", t):
        for end in range(len(t), m.start(), -1):
            try:
                j = json.loads(t[m.start():end])
                if isinstance(j, dict) and "tool" in j: return True
            except Exception: pass
            if end - m.start() > 600: break
    return False
st = re.findall(r"speculative stats:[^\n]*", err); peak = re.findall(r"vram_peak", err)
with open(out, "a") as f:
    prev = {}
    for (k, pt, ms, ct, dm), (e, turn, n) in zip(lst, meta):
        f.write(json.dumps(dict(config=cname, ctx=ctx, episode=e, turn=turn, new_tokens_nominal=n, prompt_tokens=int(pt), prefill_ms=float(ms), completion_tokens=int(ct), decode_ms=float(dm), ok=valid(txt.get(k, "")), vram_peak_mib=peakv / 2**20, text=txt.get(k, "")[:200])) + "\n")
if st: open(out + ".stats", "a").write(f"{cname} {ctx} {st[-1]}\n")
print(cname, ctx, "turns", len(lst), "of", len(files), "wall %.0fs" % (time.time() - t0)); 
if not lst: print(err[-600:])
