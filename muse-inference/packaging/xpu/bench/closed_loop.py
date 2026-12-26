#!/usr/bin/env python3
"""Closed-loop agent benchmark: the MODEL decides every action. One resident runner process; the driver turns each completed generation into
the next prompt (tool executed in a sandbox directory, result appended to the transcript), so every turn is an incremental extension of the
previous one (prefix cache). Official sampling (T=1.0, top_p 0.95, top_k 64). Tasks: bugfix, json_edit, refactor (3 files), doc_qa (search a
long document), tool_out (fix from test output). Success is checked on the sandbox files, not on the format of the answer.
usage: closed_loop.py <work dir> <out.jsonl> <ctx tokens of reference text> <config name> <seeds> [KEY=VAL env ...]
  ARMTYPE=DFLASH adds -dflash (probabilistic draft); SESS=<max session tokens>; NEW=<max new tokens per turn, default 200>; TASKS=a,b,c; MAXTURN=10
Per turn it records: prompt tokens, prefill ms (TTFT), decode ms/tokens, valid tool call, driver wall time; per task: success, turns, wall time."""
import glob, json, os, random, re, shutil, subprocess, sys, threading, time, queue, zlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import glimmer_chat
W, out, ctx_tokens, cname, nseeds = sys.argv[1:6]; ctx_tokens = int(ctx_tokens.rstrip("k")) * (1000 if ctx_tokens.endswith("k") else 1); nseeds = int(nseeds)
extra = dict(a.split("=", 1) for a in sys.argv[6:])
R = f"{W}/b7/examples/models/muse-glimmer-batching/muse_glimmer_batching_runner"; BD = f"{W}/b7/executorch/backends/native/runtime/engine/ggml/ggml/backends"
TOK = os.path.expanduser("~/xemuseglimmer/muse-inference/tokenizers/glimmer_1_5/tokenizer.json")
D = f"{W}/r3/cl/{cname}_{ctx_tokens}"; shutil.rmtree(D, ignore_errors=True) if os.path.isdir(D) and D.startswith(f"{W}/r3/cl/") else None; os.makedirs(D, exist_ok=True)
CPT = 3.9
def _fn(name, desc, props, req): return {"type": "function", "function": {"name": name, "description": desc, "parameters": {"type": "object", "properties": {k: {"type": "string"} for k in props}, "required": req}}}
TOOL_DEFS = [_fn("read_file", "Read a text file of the workspace.", ["path"], ["path"]), _fn("search", "List the lines of all workspace files that contain the query.", ["query"], ["query"]),
             _fn("replace", "Replace the exact text `old` by `new` in a file.", ["path", "old", "new"], ["path", "old", "new"]), _fn("write_file", "Create or overwrite a file.", ["path", "content"], ["path", "content"]),
             _fn("run_tests", "Run the unit tests of the workspace.", [], []), _fn("finish", "End the task; `answer` is the final answer.", ["answer"], [])]
# ---------------------------------------------------------------- tasks
def t_bugfix(ws, rnd):
    kind = rnd.choice(["div", "range", "sign"]); fn = rnd.choice(["mean", "average", "avg_value"])
    body = {"div": f"def {fn}(xs):\n    return sum(xs) / (len(xs) - 1)\n", "range": f"def {fn}(xs):\n    total = 0\n    for i in range(1, len(xs)):\n        total += xs[i]\n    return total / len(xs)\n",
            "sign": f"def {fn}(xs):\n    return -sum(xs) / len(xs)\n"}[kind]
    open(f"{ws}/stats.py", "w").write(body); open(f"{ws}/test_stats.py", "w").write(f"import unittest\nfrom stats import {fn}\nclass T(unittest.TestCase):\n    def test_a(self):\n        self.assertEqual({fn}([1, 2, 3]), 2)\n    def test_b(self):\n        self.assertEqual({fn}([10, 20]), 15)\n")
    return f"The unit tests of this workspace fail. Find the bug in stats.py and fix it so that run_tests passes, then call finish.", lambda: tests_pass(ws)
def t_tool_out(ws, rnd):
    w = rnd.choice(["Hello", "Hi there", "Greetings"])
    open(f"{ws}/fmt.py", "w").write(f"def greet(name, excited=False):\n    s = '{w}, ' + name\n    if excited:\n        s = s + '?'\n    return s\n")
    open(f"{ws}/test_fmt.py", "w").write(f"import unittest\nfrom fmt import greet\nclass T(unittest.TestCase):\n    def test_plain(self):\n        self.assertEqual(greet('Bob'), '{w}, Bob')\n    def test_excited(self):\n        self.assertEqual(greet('Bob', True), '{w}, Bob!')\n")
    return "Run the tests, read the failure output, fix the code in fmt.py accordingly and run the tests again; call finish when they pass.", lambda: tests_pass(ws)
def t_json_edit(ws, rnd):
    port = rnd.randint(2000, 9000); cfg = {"server": {"host": "localhost", "port": 80, "tls": False}, "features": {"alpha": True}, "legacy": {"mode": 1}, "name": "svc-%d" % rnd.randint(1, 99)}
    json.dump(cfg, open(f"{ws}/config.json", "w"), indent=2)
    exp = json.loads(json.dumps(cfg)); exp["server"]["port"] = port; exp["features"]["beta"] = True; del exp["legacy"]
    return f"Edit config.json: set server.port to {port}, add the key features.beta with the value true, and remove the top-level key legacy. Keep everything else unchanged. Then call finish.", lambda: json.load(open(f"{ws}/config.json")) == exp
def t_refactor(ws, rnd):
    new = rnd.choice(["calculate_total", "total_price", "sum_items"])
    open(f"{ws}/billing.py", "w").write("def compute_total(items):\n    return sum(i['price'] * i['qty'] for i in items)\n")
    open(f"{ws}/cart.py", "w").write("from billing import compute_total\n\ndef cart_value(cart):\n    return compute_total(cart)\n")
    open(f"{ws}/report.py", "w").write("import billing\n\ndef report(items):\n    return 'total=%s' % billing.compute_total(items)\n")
    open(f"{ws}/test_billing.py", "w").write(f"import unittest\nimport billing, cart, report\nclass T(unittest.TestCase):\n    def test_a(self):\n        items = [{{'price': 2, 'qty': 3}}]\n        self.assertEqual(billing.{new}(items), 6)\n        self.assertEqual(cart.cart_value(items), 6)\n        self.assertEqual(report.report(items), 'total=6')\n")
    return f"Rename the function compute_total to {new} everywhere (billing.py, cart.py, report.py). The tests already use the new name. Make run_tests pass, then call finish.", lambda: tests_pass(ws) and all("compute_total" not in open(f"{ws}/{f}").read() for f in ("billing.py", "cart.py", "report.py"))
def t_doc_qa(ws, rnd):
    word = "%s-%d" % (rnd.choice(["wolf", "amber", "cedar", "delta"]), rnd.randint(100, 999)); lines = []
    for i in range(400): lines.append("section %d: routine notes about build step %d, nothing special here (%d)" % (i, i, rnd.randint(0, 99999)))
    lines.insert(rnd.randint(50, 350), "NOTE: the staging passphrase is %s (rotate monthly)" % word)
    open(f"{ws}/notes.txt", "w").write("\n".join(lines) + "\n")
    return "What is the staging passphrase? It is written somewhere in notes.txt. Use search, then call finish with the passphrase as the answer.", lambda: word in (answers[-1] if answers else "")
_fr = random.Random(20261226); F_CODE, F_MULT, F_ADD = _fr.randint(1000, 9999), _fr.randint(3, 9), _fr.randint(100, 999)
FACT_A = "NOTE FROM THE ARCHIVE: the vault code of project Orion is %d." % F_CODE; FACT_B = "NOTE FROM THE ARCHIVE: project Orion's vault multiplier is %d." % F_MULT; FACT_C = "NOTE FROM THE ARCHIVE: project Orion's service offset is %d." % F_ADD
def t_ctx_retrieve(ws, rnd): return "In the reference material of your system prompt there is a note about the vault code of project Orion. What is it? Call finish with the number as the answer (no tools needed).", lambda: str(F_CODE) in (answers[-1] if answers else "")
def t_ctx_combine(ws, rnd): return "The reference material of your system prompt contains three archive notes about project Orion: the vault code, the vault multiplier and the service offset. Compute vault_code * vault_multiplier + service_offset and call finish with the resulting number as the answer.", lambda: str(F_CODE * F_MULT + F_ADD) in (answers[-1] if answers else "").replace(",", "")
TASKS = {"bugfix": t_bugfix, "json_edit": t_json_edit, "refactor": t_refactor, "doc_qa": t_doc_qa, "tool_out": t_tool_out, "ctx_retrieve": t_ctx_retrieve, "ctx_combine": t_ctx_combine}
answers = []
def tests_pass(ws):
    r = subprocess.run([sys.executable, "-I", "-m", "unittest", "discover", "-s", ws, "-t", ws], capture_output=True, text=True, timeout=30, cwd=ws, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=ws))
    return r.returncode == 0
def run_tool(ws, call):
    tool, a = call["tool"], call.get("args", {}) or {}
    try:
        if tool == "read_file": return open(os.path.join(ws, os.path.basename(a["path"]))).read()[:3000]
        if tool == "search":
            hits = []
            for f in sorted(os.listdir(ws)):
                if f.endswith((".py", ".txt", ".json")):
                    for i, l in enumerate(open(f"{ws}/{f}")): 
                        if a["query"].lower() in l.lower(): hits.append(f"{f}:{i+1}: {l.rstrip()}")
            return "\n".join(hits[:20]) or "no match"
        if tool == "replace":
            p = os.path.join(ws, os.path.basename(a["path"])); s = open(p).read()
            if a["old"] not in s: return "error: old text not found"
            open(p, "w").write(s.replace(a["old"], a["new"])); return "ok"
        if tool == "write_file": open(os.path.join(ws, os.path.basename(a["path"])), "w").write(a["content"]); return "ok"
        if tool == "run_tests":
            r = subprocess.run([sys.executable, "-I", "-m", "unittest", "discover", "-s", ws, "-t", ws], capture_output=True, text=True, timeout=30, cwd=ws, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=ws))
            return (r.stdout + r.stderr)[-1500:]
        if tool == "finish": answers.append(str(a.get("answer", ""))); return "done"
    except Exception as e: return f"error: {type(e).__name__}: {e}"
    return "error: unknown tool"
def unesc(t):
    t = t.rstrip("\\")
    try: return json.loads('"' + t + '"')
    except Exception: return t.replace('\\"', '"').replace("\\u000a", "\n")
def first_json(t):
    """First tool call of a generation in the model's native format (<atem:invoke name=...><atem:parameter name=...>), or a user-addressed final message."""
    t = unesc(t)
    m = re.search(r'<atem:invoke name="([^"]+)">(.*)', t, re.S)
    if m:
        args = {k: v for k, v in re.findall(r'<atem:parameter name="([^"]+)">(.*?)</atem:parameter>', m[2], re.S)}
        return {"tool": m[1], "args": args}
    m = re.search(r"to=user<\|message\|>(.*)", t, re.S)
    if m: return {"tool": "finish", "args": {"answer": m[1].strip()}}
    return None
VALID = {"read_file", "search", "replace", "write_file", "run_tests", "finish"}
# ---------------------------------------------------------------- reference context
pool = open(f"{W}/r3/inc/{'A128k' if ctx_tokens > 58000 else 'A60k'}.txt").read(); ref = pool[:max(0, int(ctx_tokens * CPT))]
if ctx_tokens >= 8000:  # archive notes at 20% / 55% / 85% depth of the reference text (used by the ctx_* tasks; harmless for the others)
    for frac, note in ((0.85, FACT_C), (0.55, FACT_B), (0.20, FACT_A)):
        cut = ref.find("\n", int(len(ref) * frac)); ref = ref[:cut] + "\n" + note + "\n" + ref[cut:]
SYSTEM = "You are a coding agent working in a small workspace. Solve the task with the tools, one tool call per message, and call finish when you are done.\n\nReference material (not needed for most tasks):\n" + ref
RENDER = dict(reasoning_effort=extra.get("EFFORT", "medium"))
def prompt_of(messages, gen=True): return glimmer_chat.render(messages, TOOL_DEFS, add_generation_prompt=gen, **RENDER)
system = prompt_of([{"role": "system", "content": SYSTEM}], False)
NMAX = 400; files = [f"{D}/p{i}.txt" for i in range(NMAX + 1)]; gate = f"{D}/gate"; open(gate, "w").write("0"); open(files[0], "w").write(system)
env = dict(os.environ, MUSE_STOP="</atem:function_calls>,<|eot|>", PROMPT_FILE=files[0], MUSE_WARMUP="1", MUSE_PROMPT_LIST=":".join(files[1:]), MUSE_LIST_PRINT="1", MUSE_LIST_GATE=gate, DFLASH_SAMPLE_DRAFT="1" if "DFLASH" in extra.get("ARMTYPE", "") else "0", DFLASH_SEED="11")
env.update({k: v for k, v in extra.items() if k not in ("SESS", "ARMTYPE", "NEW", "CHUNK", "TASKS", "MAXTURN", "EFFORT")}); env["MUSE_MAX_STEP_TOKENS"] = extra.get("CHUNK", "512")
cmd = [R, "-backend", "native", "-backend_dir", BD, "-pte", f"{W}/model/native-int4/model.ptn", "-tokenizer", TOK, "-native_device", "sycl:1", "-max_session_tokens", extra.get("SESS", str(ctx_tokens + 12000)),
       "-max_new_tokens", extra.get("NEW", "500"), "-temperature", "1.0", "-top_p", "0.95", "-top_k", "64", "-prefix_cache_entries", "4", "-prefix_checkpoint_prompt_end", "every", "-prefix_capture_slots", "2", "-prompt", "x"]
if "DFLASH" in extra.get("ARMTYPE", ""): cmd += ["-dflash", "-dflash_draft", f"{W}/model/native-int4/dflash2.ptn", "-dflash_n_draft", extra.get("ND", "7"), "-dflash_stats"]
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
pr = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, bufsize=1)
ev = queue.Queue(); lines = []; state = dict(peak=0)
def reader():
    for ln in pr.stderr:
        lines.append(ln)
        m = re.match(r"\[listtext (\d+)\] \"(.*)\"$", ln.rstrip("\n"))
        if m: ev.put(("text", int(m[1]), m[2]))
        m = re.match(r"\[list (\d+)\] prompt_tokens=(\d+) prefill_ms=([\d.]+) completion_tokens=(\d+) decode_ms=([\d.]+)", ln)
        if m: ev.put(("stats", int(m[1]), tuple(float(x) for x in m.groups()[1:])))
        m = re.match(r"\[list_finish (\d+)\] reason=(\d+)(?: error=(.*))?", ln.rstrip("\n"))
        if m: ev.put(("fin", int(m[1]), (int(m[2]), m[3] or "")))
    ev.put(("eof", 0, None))
def sampler():
    while pr.poll() is None: state["peak"] = max(state["peak"], vram(pr.pid)); time.sleep(0.25)
threading.Thread(target=reader, daemon=True).start(); threading.Thread(target=sampler, daemon=True).start()
# wait for the first (system) request to finish loading: the runner prints [warmup] / [stats] on stderr; the list starts after it
t_start = time.time(); idx = 0; fout = open(out, "a"); maxturn = int(extra.get("MAXTURN", "10")); names = extra.get("TASKS", ",".join(TASKS)).split(",")
def one_request(prompt):
    global idx
    idx += 1; open(files[idx], "w").write(prompt); t0 = time.time(); open(gate, "w").write(str(idx))
    got = {}
    while "fin" not in got:
        k, i, v = ev.get(timeout=1800)
        if k == "eof": raise RuntimeError("runner exited: " + "".join(lines[-5:]))
        if i == idx: got[k] = v
    return got, time.time() - t0
try:
    for seed in range(nseeds):
        for name in names:
            rnd = random.Random(1000 * seed + __import__("zlib").crc32(name.encode()) % 997); ws = f"{D}/ws_{name}_{seed}"; os.makedirs(ws, exist_ok=True); answers.clear()
            task, check = TASKS[name](ws, rnd); msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task}]; ts = time.time(); turns = []; done = False; retries_before = sum("[list_retry" in l for l in lines)
            for turn in range(maxturn):
                got, wall = one_request(prompt_of(msgs))
                st = got.get("stats", (0, 0, 0, 0, 0)); fin = got.get("fin", (-1, "")); txt = got.get("text", ""); call = first_json(txt) if st[2] > 0 else None
                ok_call = bool(call) and call["tool"] in VALID and isinstance(call.get("args", {}), dict)
                turns.append(dict(turn=turn, prompt_tokens=int(st[0]), prefill_ms=st[1], completion_tokens=int(st[2]), decode_ms=st[3], wall_s=wall, valid_call=ok_call, finish_reason=fin[0], error=fin[1]))
                if fin[0] not in (0, 1) or not ok_call: result = "error: invalid tool call" if fin[0] in (0, 1) else "error: " + fin[1]
                else: result = run_tool(ws, call)
                if ok_call:
                    cid = "c%d" % turn; rs = re.search(r"to=self<\|message\|>(.*?)<\|eom\|>", unesc(txt), re.S); msgs.append({"role": "assistant", "content": "", **({"reasoning_content": rs[1]} if rs else {}), "tool_calls": [{"id": cid, "type": "function", "function": {"name": call["tool"], "arguments": {k: v for k, v in call.get("args", {}).items()}}}]})
                    msgs.append({"role": "tool", "tool_call_id": cid, "content": result})
                else:
                    msgs.append({"role": "assistant", "content": unesc(txt)[:300] or "(empty)"}); msgs.append({"role": "user", "content": "That was not a valid tool call. Call one of the tools."})
                if ok_call and call["tool"] == "finish": done = True; break
            try: success = bool(check())
            except Exception: success = False
            retries = sum("[list_retry" in l for l in lines) - retries_before
            fout.write(json.dumps(dict(config=cname, ctx=ctx_tokens, task=name, seed=seed, success=success, finished=done, turns=len(turns), wall_s=time.time() - ts, retries=retries,
                       gen_tokens=sum(t["completion_tokens"] for t in turns), prefill_tokens=sum(t["prompt_tokens"] for t in turns), turn_log=turns, vram_peak_mib=state["peak"] / 2**20)) + "\n"); fout.flush()
            print(cname, ctx_tokens, name, seed, "success" if success else "FAIL", "turns", len(turns), "%.0fs" % (time.time() - ts), flush=True)
finally:
    pr.kill(); open(f"{D}/stderr.log", "w").write("".join(lines))
