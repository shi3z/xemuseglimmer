#!/usr/bin/env python3
"""Multi-agent intelligence benchmark (Phase 7). One batching worker (JSONL), tasks with programmatic checkers, six harness configurations on the same worker:
  single | flat (K independent attempts + vote / visible-test selection) | hier (planner -> workers -> aggregator) | hypver (hypotheses -> verification -> pick)
  | debate (2 proposers -> critic -> reviser) | specialists (router picks specialist roles -> specialists -> merger).
Every model call uses official sampling (temp 1.0, top-p 0.95, top-k 64) and a distinct seed. Records, per (config, breadth, task): correct, generated tokens, wall seconds, number of calls.
usage: ma_intel.py <work> <out.jsonl> <config> <breadth> <n_per_category> [SEED=..]"""
import json, os, random, re, subprocess, sys, threading, time, queue, collections, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import glimmer_chat
W, OUT, CONFIG, BREADTH, NPC = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]); X = dict(a.split("=", 1) for a in sys.argv[6:]); SEED = int(X.get("SEED", "0"))
# ------------------------------------------------------------------ tasks (deterministic given the instance index)
def t_math(i):
    r = random.Random(1000 + i); a, b, c, d = r.randint(12, 60), r.randint(3, 9), r.randint(10, 40), r.randint(2, 7)
    q = f"A workshop makes {a} chairs per day for {b} days. Each chair sells for {c} dollars, but every {d}th chair of the whole production is given away for free. How many dollars does the workshop earn in total? Answer with a single integer."
    n = a * b; return dict(cat="math", prompt=q, answer=n - n // d, kind="int", c=c) | dict(answer=(n - n // d) * c)
def t_multidoc(i):
    r = random.Random(2000 + i); cities = ["Arden", "Brill", "Corva", "Dunmore"]; pop = {c: r.randint(10, 90) * 1000 for c in cities}; tax = {c: r.randint(2, 9) for c in cities}; a, b = r.sample(cities, 2)
    docs = "\n\n".join(f"[Document {k + 1}]\n" + t for k, t in enumerate([" ".join(f"The population of {c} is {pop[c]}." for c in cities), " ".join(f"The local tax rate of {c} is {tax[c]} percent." for c in cities), "Both figures are from the 2020 census and are exact."]))
    q = f"{docs}\n\nQuestion: How many people live in {a} and {b} together, multiplied by the tax rate of {a} (in percent, as a whole number)? Answer with a single integer."
    return dict(cat="multidoc", prompt=q, answer=(pop[a] + pop[b]) * tax[a], kind="int")
def t_bug(i):
    r = random.Random(3000 + i); k = r.randint(2, 6); lines = ["def total(xs):", "    s = 0", "    for x in xs:", f"        if x > {k}:", "            s += x", "    return s", ""]; bug = r.choice([4, 5])
    if bug == 5: lines[4] = "            s -= x"
    else: lines[3] = f"        if x < {k}:"
    code = "\n".join(f"{n + 1}: {l}" for n, l in enumerate(lines)); q = f"The function below should return the sum of all elements that are greater than {k}, but it is wrong.\n\n{code}\n\nWhich single line number contains the bug? Answer with the line number only."
    return dict(cat="bug", prompt=q, answer=bug if bug == 5 else 4, kind="int")
CODE = [("second_largest(xs)", "return the second largest distinct value of a list of ints (None if there is none)", [(([3, 1, 2],), 2), (([5, 5],), None), (([1, 9, 9, 4],), 4)]),
        ("rle(s)", "run-length encode a string: 'aaabcc' -> 'a3b1c2'", [(("aaabcc",), "a3b1c2"), (("",), ""), (("zz",), "z2")]),
        ("flatten(xs)", "flatten an arbitrarily nested list of ints into a flat list", [(([1, [2, [3]], 4],), [1, 2, 3, 4]), (([],), []), (([[1], [[2]]],), [1, 2])]),
        ("balanced(s)", "return True if the brackets ()[]{} in s are balanced", [(("([]{})",), True), (("(]",), False), (("",), True)]),
        ("fib_mod(n, m)", "return the n-th Fibonacci number (fib(0)=0, fib(1)=1) modulo m", [((10, 100), 55), ((0, 7), 0), ((30, 1000), 840)]),
        ("anagram_groups(ws)", "group words that are anagrams of each other; return a list of groups sorted by first word, each group sorted", [((["tea", "eat", "bat", "ate"],), [["ate", "eat", "tea"], ["bat"]]), (([],), [])])]
def t_code(i):
    sig, desc, tests = CODE[i % len(CODE)]; name = sig.split("(")[0]; ex = tests[0]
    q = f"Write a Python function `{sig}` that will {desc}. Example: {name}{ex[0] if len(ex[0]) > 1 else '(' + repr(ex[0][0]) + ')'} == {ex[1]!r}. Reply with the complete function in one ```python code block and nothing else."
    return dict(cat="code", prompt=q, answer=None, kind="code", name=name, tests=tests, visible=tests[:1])
def t_longctx(i):
    r = random.Random(4000 + i); pool = open(f"{W}/r3/inc/A8k.txt", errors="replace").read()[: int(CTXCH)]; a, b = r.randint(100, 999), r.randint(2, 9)
    for frac, s in ((0.7, f"ARCHIVE NOTE: the gate multiplier is {b}."), (0.25, f"ARCHIVE NOTE: the gate base value is {a}.")):
        cut = pool.find("\n", int(len(pool) * frac)); pool = pool[:cut] + "\n" + s + "\n" + pool[cut:]
    return dict(cat="longctx", prompt=f"{pool}\n\nQuestion: The text above contains two archive notes (gate base value and gate multiplier). What is their product? Answer with a single integer.", answer=a * b, kind="int")
CTXCH = int(X.get("CTXCH", "12000"))
def tasks():
    return [f(i) for f in (t_math, t_multidoc, t_bug, t_code, t_longctx) for i in range(NPC)]
def run_code(src, name, tests):
    prog = src + "\nimport json,sys\nres=[]\n" + "".join(f"try:\n    res.append({name}(*{a!r}) == {e!r})\nexcept Exception:\n    res.append(False)\n" for a, e in tests) + "print(json.dumps(res))\n"
    with tempfile.TemporaryDirectory() as d:
        open(f"{d}/m.py", "w").write(prog)
        try: p = subprocess.run([sys.executable, "-I", f"{d}/m.py"], capture_output=True, text=True, timeout=10, cwd=d); return json.loads(p.stdout.strip().splitlines()[-1]) if p.returncode == 0 and p.stdout.strip() else None
        except Exception: return None
def extract_code(t):
    m = re.findall(r"```(?:python)?\n(.*?)```", t, re.S); return m[-1] if m else None
def final_text(raw):
    m = list(re.finditer(r"to=user<\|message\|>", raw)); t = raw[m[-1].end():] if m else raw
    return re.sub(r"<\|[^>]*\|>", "", t).strip()
def last_int(t):
    v = re.findall(r"-?\d[\d,]*", t.replace("*", "")); return int(v[-1].replace(",", "")) if v else None
def check(task, answer_text):
    if task["kind"] == "int": return last_int(answer_text) == task["answer"]
    src = extract_code(answer_text); return bool(src) and (lambda r: r is not None and all(r))(run_code(src, task["name"], task["tests"]))
# ------------------------------------------------------------------ worker
TOK = os.path.expanduser("~/xemuseglimmer/muse-inference/tokenizers/glimmer_1_5/tokenizer.json"); BD = f"{W}/b7/executorch/backends/native/runtime/engine/ggml/ggml/backends"; R = f"{W}/b7/examples/models/muse-glimmer-batching/muse_glimmer_batching_worker"
env = dict(os.environ, MUSE_MAX_STEP_TOKENS="512", MUSE_WARMUP="0", KV_PREALLOC="auto"); env.pop("KV_WIN_SLOTS", None)
cmd = [R, "-backend", "native", "-backend_dir", BD, "-pte", f"{W}/model/native-int4/model.ptn", "-tokenizer", TOK, "-native_device", "sycl:1", "-max_session_tokens", str(CTXCH // 3 + 9000), "-max_sessions", "20", "-max_decode_sequences", "8", "-max_inflight_requests", "16"]
errf = open(f"{W}/r3/mi_{CONFIG}{BREADTH}{X.get('EFFORT', '')}.err", "w"); pr = subprocess.Popen(cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errf, text=True, bufsize=1)
ev = {}; lock = threading.Lock(); ready = threading.Event(); rid_c = [0]; tok_total = [0]; ncalls = [0]
def reader():
    for ln in pr.stdout:
        try: m = json.loads(ln)
        except Exception: continue
        if m.get("ready"): ready.set(); continue
        with lock: q = ev.get(m.get("request_id"))
        if q is not None: q.put(m)
threading.Thread(target=reader, daemon=True).start(); ready.wait(900)
def gen(prompt, max_new=450, effort=None):
    effort = effort or X.get("EFFORT", "medium")
    """One model call; returns (final_text, generated_tokens)."""
    text = glimmer_chat.render([{"role": "user", "content": prompt}], None, True, reasoning_effort=effort)
    with lock: rid_c[0] += 1; rid = rid_c[0]; ev[rid] = queue.Queue(); sd = SEED * 100003 + rid * 7919
    sid = f"c{rid}"; pr.stdin.write(json.dumps(dict(op="generate", request_id=rid, session_id=sid, prompt=text, max_new_tokens=max_new, temperature=1.0, top_p=0.95, top_k=64, seed=sd, stop=["<|eot|>"])) + "\n"); pr.stdin.flush()
    out = []
    while True:
        m = ev[rid].get(timeout=1800)
        if "token" in m: out.append(m["token"])
        elif m.get("done") or "error" in m: break
    with lock: rid_c[0] += 1; r2 = rid_c[0]; ev[r2] = queue.Queue()
    pr.stdin.write(json.dumps(dict(op="close", request_id=r2, session_id=sid)) + "\n"); pr.stdin.flush(); ev[r2].get(timeout=600)
    n = m.get("completion_tokens", 0) or 0
    with lock: tok_total[0] += n; ncalls[0] += 1
    return final_text("".join(out)), n
def par(fns):
    res = [None] * len(fns); ths = []
    for i, f in enumerate(fns):
        def w(i=i, f=f): res[i] = f()
        t = threading.Thread(target=w); t.start(); ths.append(t)
    [t.join() for t in ths]; return res
# ------------------------------------------------------------------ harness configurations. each returns the final answer text
def vote(task, answers):
    if task["kind"] == "int":
        c = collections.Counter(last_int(a) for a in answers if last_int(a) is not None); return str(c.most_common(1)[0][0]) if c else (answers[0] if answers else "")
    vis = task["visible"]
    for a in answers:
        src = extract_code(a)
        if src and (lambda r: r is not None and all(r))(run_code(src, task["name"], vis)): return a
    return answers[0]
def cfg_single(task): return gen(task["prompt"])[0]
def cfg_flat(task): return vote(task, par([lambda: gen(task["prompt"])[0] for _ in range(BREADTH)]))
def cfg_hier(task):
    plan = gen("Break the following problem into at most 3 short numbered steps that, executed in order, solve it. Do not solve it.\n\n" + task["prompt"], 200, "low")[0]
    parts = par([lambda k=k: gen(f"Problem:\n{task['prompt']}\n\nPlan:\n{plan}\n\nCarry out the plan and solve the problem. Give the final answer in the form requested.")[0] for k in range(BREADTH)])
    return gen("Problem:\n" + task["prompt"] + "\n\nCandidate solutions:\n" + "\n---\n".join(p[-700:] for p in parts) + "\n\nCombine them: decide which is right and state the final answer in the form requested.", 300, "low")[0]
def cfg_hypver(task):
    hyp = par([lambda: gen(task["prompt"] + "\n\nGive only your best guess for the final answer in the requested form, no explanation.", 200, "low")[0] for _ in range(BREADTH)])
    if task["kind"] == "code":  # verification by execution of the visible example
        return vote(task, hyp) if any(extract_code(h) for h in hyp) else hyp[0]
    cands = [h for h in dict.fromkeys(last_int(h) for h in hyp) if h is not None]
    if not cands: return hyp[0]
    verdicts = par([lambda c=c: gen(f"Problem:\n{task['prompt']}\n\nA colleague proposes the answer {c}. Work the problem independently and carefully. Reply with the final answer in the requested form.", 450)[0] for c in cands])
    ok = [c for c, v in zip(cands, verdicts) if last_int(v) == c]; return str(ok[0] if ok else last_int(verdicts[0]) or cands[0])
def cfg_debate(task):
    props = par([lambda: gen(task["prompt"])[0] for _ in range(max(2, BREADTH))])
    crit = gen("Problem:\n" + task["prompt"] + "\n\nTwo proposed solutions:\n(A) " + props[0][-600:] + "\n(B) " + props[1][-600:] + "\n\nAct as a critic: find mistakes in each, and say which one (if any) is correct.", 300, "low")[0]
    return gen("Problem:\n" + task["prompt"] + "\n\nSolutions:\n(A) " + props[0][-500:] + "\n(B) " + props[1][-500:] + "\n\nCritique:\n" + crit[-500:] + "\n\nWrite the final, corrected solution and answer in the form requested.", 400)[0]
ROLES = {"math": "a careful arithmetic specialist who computes step by step", "multidoc": "a reading specialist who extracts exactly the needed figures from each document", "bug": "a debugging specialist who traces the code line by line", "code": "a senior Python engineer who writes correct, tested code", "longctx": "a retrieval specialist who locates the requested notes in long text"}
def cfg_spec(task):
    cat = gen("Pick exactly one word that best describes the kind of problem below: math, multidoc, bug, code or longctx.\n\n" + task["prompt"][-1500:], 40, "low")[0].lower()
    role = next((c for c in ROLES if c in cat), task["cat"] if False else "math")
    team = par([lambda r=r: gen(f"You are {ROLES[r]}.\n\n" + task["prompt"])[0] for r in ([role] * max(1, BREADTH - 1) + ["math" if role != "math" else "bug"])[:BREADTH]])
    return vote(task, team)
CFGS = dict(single=cfg_single, flat=cfg_flat, hier=cfg_hier, hypver=cfg_hypver, debate=cfg_debate, specialists=cfg_spec)
rows = []; T = tasks(); t0 = time.time()
for k, task in enumerate(T):
    n0, c0, ts = tok_total[0], ncalls[0], time.time()
    try: ans = CFGS[CONFIG](task); ok = check(task, ans)
    except Exception as e: ans, ok = "ERR " + repr(e)[:100], False
    rows.append(dict(config=CONFIG, breadth=BREADTH, seed=SEED, cat=task["cat"], idx=k, correct=bool(ok), tokens=tok_total[0] - n0, calls=ncalls[0] - c0, wall_s=time.time() - ts))
    print(k, task["cat"], ok, rows[-1]["tokens"], "%.1fs" % rows[-1]["wall_s"], flush=True)
try: pr.stdin.close()
except Exception: pass
time.sleep(1); pr.terminate()
with open(OUT, "a") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
print(CONFIG, BREADTH, "accuracy %.3f tokens/task %.0f wall/task %.1fs total %.0fs" % (sum(r["correct"] for r in rows) / len(rows), sum(r["tokens"] for r in rows) / len(rows), sum(r["wall_s"] for r in rows) / len(rows), time.time() - t0))
