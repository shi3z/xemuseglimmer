#!/usr/bin/env python3
"""Round 10 Phase 2: multi-agent intelligence on difficulty-calibrated hard tasks.
usage: ma_hard.py <work> <out.jsonl> <mode> [KEY=VAL ...]
 mode tune   : single-agent calibration on the TUNE split. KEYS: CATS=a,b  DS=0,1,2  NPER=3  EFFORT=medium  MAXNEW=1800  SEED=1
 mode eval   : one method on the FINAL split. KEYS: METHOD=single|extended|repeat|parallel|bestofn|genver|debate|hier|hier_nover|specialists|tree  N=4  PROBLEMS=file.json (list of [cat,d,i])  SEED=1
Official sampling (T=1.0, top-p 0.95, top-k 64) for every call; seeds differ per call. Per problem records tokens, prompt tokens, wall seconds, number of calls, correctness, first-attempt correctness and recovery."""
import json, os, re, subprocess, sys, threading, time, queue, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import glimmer_chat, mh_tasks as T
W, OUT, MODE = sys.argv[1:4]; X = dict(a.split("=", 1) for a in sys.argv[4:]); SEED = int(X.get("SEED", "1"))
TOK = os.path.expanduser("~/xemuseglimmer/muse-inference/tokenizers/glimmer_1_5/tokenizer.json"); BD = f"{W}/b7/executorch/backends/native/runtime/engine/ggml/ggml/backends"; R = f"{W}/b7/examples/models/muse-glimmer-batching/muse_glimmer_batching_worker"
env = dict(os.environ, MUSE_MAX_STEP_TOKENS="512", MUSE_WARMUP="0", KV_PREALLOC="auto"); env.pop("KV_WIN_SLOTS", None)
cmd = [R, "-backend", "native", "-backend_dir", BD, "-pte", f"{W}/model/native-int4/model.ptn", "-tokenizer", TOK, "-native_device", "sycl:1", "-max_session_tokens", "20000", "-max_sessions", "24", "-max_decode_sequences", "8", "-max_inflight_requests", "24", "-prefix_cache_entries", "8"]
errf = open(f"{W}/r3/mh_{MODE}_{X.get('METHOD', '')}{X.get('SEED', '1')}.err", "w"); pr = subprocess.Popen(cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errf, text=True, bufsize=1)
ev = {}; lock = threading.Lock(); ready = threading.Event(); rid_c = [0]
def reader():
    for ln in pr.stdout:
        try: m = json.loads(ln)
        except Exception: continue
        if m.get("ready"): ready.set(); continue
        with lock: q = ev.get(m.get("request_id"))
        if q is not None: q.put(m)
threading.Thread(target=reader, daemon=True).start(); ready.wait(900)
def final_text(raw):
    m = list(re.finditer(r"to=user<\|message\|>", raw)); t = raw[m[-1].end():] if m else raw
    return re.sub(r"<\|[^>]*\|>", "", t).strip()
class Acct:
    def __init__(s): s.tok = 0; s.ptok = 0; s.calls = 0; s.l = threading.Lock(); s.cands = []; s.calls_log = []
def gen(prompt, A, max_new=1800, effort="medium"):
    t_call = time.time(); text = glimmer_chat.render([{"role": "user", "content": prompt}], None, True, reasoning_effort=effort)
    with lock: rid_c[0] += 1; rid = rid_c[0]; ev[rid] = queue.Queue(); sd = SEED * 100003 + rid * 7919
    sid = f"c{rid}"; pr.stdin.write(json.dumps(dict(op="generate", request_id=rid, session_id=sid, prompt=text, max_new_tokens=max_new, temperature=1.0, top_p=0.95, top_k=64, seed=sd, stop=["<|eot|>"])) + "\n"); pr.stdin.flush()
    out = []; m = {}
    while True:
        try: m = ev[rid].get(timeout=1800)
        except queue.Empty: m = {"error": "timeout"}; break
        if "token" in m: out.append(m["token"])
        elif m.get("done") or "error" in m: break
    with lock: rid_c[0] += 1; r2 = rid_c[0]; ev[r2] = queue.Queue()
    pr.stdin.write(json.dumps(dict(op="close", request_id=r2, session_id=sid)) + "\n"); pr.stdin.flush()
    try: ev[r2].get(timeout=600)
    except queue.Empty: pass
    with A.l: A.tok += m.get("completion_tokens", 0) or 0; A.ptok += m.get("prefilled_prompt_tokens", 0) or 0; A.calls += 1; A.calls_log.append((m.get("completion_tokens", 0) or 0, m.get("prefilled_prompt_tokens", 0) or 0, round(time.time() - t_call, 2)))
    return final_text("".join(out))
def par(fns):
    res = [None] * len(fns); ths = []
    for i, f in enumerate(fns):
        def w(i=i, f=f): res[i] = f()
        t = threading.Thread(target=w); t.start(); ths.append(t)
    [t.join() for t in ths]; return res
# ---------------------------------------------------------------- candidate selection helpers (no access to the hidden answer)
def signature(task, text):
    k = task["kind"]
    if k == "int": return T.last_int(text)
    if k == "code":
        bl = T.code_blocks(text); r = T.run_code_tests(bl[-1], task["name"], task["tests"][2:]) if bl else None; return None if r is None else json.dumps(r)   # behaviour on extra inputs without expected values is NOT used: see below
    if k == "files": r = T.run_files(task, T.parse_files(text, task["files"])); return None if r is None else json.dumps(r)
    if k == "moves": g = T.apply_moves(task, text); return None if g is None else (not any(map(any, g)))
def behaviour(task, text):
    """Cluster key that needs no oracle: code -> outputs on the VISIBLE inputs plus fresh random-free probe list is unavailable, so use pass/fail of visible examples; files -> test-suite output; int -> the integer; moves -> solved?"""
    k = task["kind"]
    if k == "code": fb = T.visible_feedback(task, text); return None if fb is None else fb[0]
    if k == "files": r = T.run_files(task, T.parse_files(text, task["files"])); return None if r is None else json.dumps(r)
    if k == "int": return T.last_int(text)
    if k == "moves": g = T.apply_moves(task, text); return None if g is None else (not any(map(any, g)))
def good(task, text):
    """Agent-visible success test (execution of visible examples / simulator); None if the task has none."""
    fb = T.visible_feedback(task, text); return None if fb is None else fb[0]
def pick(task, texts):
    texts = [t for t in texts if t]
    if not texts: return ""
    if task["kind"] in ("code", "moves"):
        for t in texts:
            if good(task, t): return t
        return texts[0]
    keys = [behaviour(task, t) for t in texts]; c = collections.Counter(k for k in keys if k is not None)
    if not c: return texts[0]
    best = c.most_common(1)[0][0]; return texts[keys.index(best)]
SUFFIX = {"int": "End with the final answer as a single integer.", "code": "Reply with the complete function in one ```python code block.", "files": "Reply with the corrected complete contents of every file you change, each in a ```python block preceded by `### <filename>`.", "moves": "End with the moves in a final ```moves block."}
# ---------------------------------------------------------------- the ten methods. each returns (final text, first_attempt_text)
def m_single(task, A, N, **k): t = gen(task["prompt"], A); return t, t
def m_extended(task, A, N, **k): t = gen(task["prompt"], A, 5000, "high"); return t, t
def m_repeat(task, A, N, **k):
    first = None; tries = []
    for _ in range(N):
        t = gen(task["prompt"], A); first = first or t; tries.append(t); g = good(task, t)
        if g: return t, first
        if g is None and len(tries) >= 2 and behaviour(task, tries[-1]) is not None and behaviour(task, tries[-1]) == behaviour(task, tries[-2]): return t, first
    return pick(task, tries), first
def m_parallel(task, A, N, **k): xs = par([lambda: gen(task["prompt"], A) for _ in range(N)]); A.cands = list(xs); return pick(task, xs), xs[0]
def m_bestofn(task, A, N, **k):
    xs = par([lambda: gen(task["prompt"], A) for _ in range(N)]); A.cands = list(xs)
    def sc(x):
        v = gen(f"Problem:\n{task['prompt']}\n\nCandidate answer:\n{x[-1500:]}\n\nRate how likely the candidate is fully correct from 1 (wrong) to 9 (certainly correct). Reply with a single digit.", A, 40, "low"); d = re.findall(r"[1-9]", v); return int(d[-1]) if d else 1
    s = par([lambda x=x: sc(x) for x in xs]); return xs[max(range(len(xs)), key=lambda i: s[i])], xs[0]
def m_genver(task, A, N, **k):
    t = gen(task["prompt"], A); first = t
    for _ in range(2):
        fb = T.visible_feedback(task, t); obs = ("\nExecution feedback: " + fb[1]) if fb else ""
        v = gen(f"Problem:\n{task['prompt']}\n\nProposed solution:\n{t[-2500:]}{obs}\n\nYou are a strict reviewer. Independently check the solution. Start your reply with `VERDICT: CORRECT` or `VERDICT: INCORRECT`, then list the concrete errors.", A, 900)
        if "VERDICT: CORRECT" in v and not (fb and not fb[0]): return t, first
        t = gen(f"Problem:\n{task['prompt']}\n\nYour previous attempt:\n{t[-2000:]}\n\nA reviewer reports:\n{v[-900:]}{obs}\n\nSolve the problem again, fixing the reported errors. {SUFFIX[task['kind']]}", A)
    return t, first
def m_debate(task, A, N, **k):
    xs = par([lambda: gen(task["prompt"], A) for _ in range(2)]); A.cands = list(xs)
    crit = gen(f"Problem:\n{task['prompt']}\n\n(A)\n{xs[0][-1200:]}\n\n(B)\n{xs[1][-1200:]}\n\nAct as a critic: find concrete mistakes in each and say which one (if any) is right.", A, 700)
    t = gen(f"Problem:\n{task['prompt']}\n\n(A)\n{xs[0][-1000:]}\n\n(B)\n{xs[1][-1000:]}\n\nCritique:\n{crit[-800:]}\n\nWrite the final, corrected solution. {SUFFIX[task['kind']]}", A); return t, xs[0]
APPROACHES = ["work it out directly and carefully, line by line", "work backwards from the requirements / check small cases first", "find an alternative formulation or a different method than the obvious one", "look for subtle traps, edge cases and special conditions first"]
def m_hier(task, A, N, verify_mid=True, **k):
    ws = par([lambda a=APPROACHES[i % 4]: gen(f"{task['prompt']}\n\nYour approach: {a}.", A) for i in range(N)]); first = ws[0]; ok = list(ws); A.cands = list(ws)
    if verify_mid:
        def chk(w): v = gen(f"Problem:\n{task['prompt']}\n\nA worker's solution:\n{w[-1800:]}\n\nCheck this solution step by step for mistakes. Reply `VALID` or `INVALID` first, then one sentence why.", A, 500, "medium"); return "INVALID" not in v.upper().split("\n")[0]
        flags = par([lambda w=w: chk(w) for w in ws]); ok = [w for w, f in zip(ws, flags) if f] or ws
        ex = [w for w in ok if good(task, w)]; ok = ex or ok
    agg = gen(f"Problem:\n{task['prompt']}\n\nIndependent solutions (each already checked):\n" + "\n----\n".join(w[-900:] for w in ok) + f"\n\nDecide which is correct and give the final solution. {SUFFIX[task['kind']]}", A, 1200, "low"); return agg, first
def m_hier_nover(task, A, N, **k): return m_hier(task, A, N, verify_mid=False)
ROLES = {"math": ["a careful calculator who tabulates every step", "a skeptic who re-derives the result by a different route"], "algo": ["an implementer", "a tester who hunts edge cases and writes the final code", "an algorithm analyst who checks correctness of the recurrence"], "files": ["a reader who traces data flow between modules", "a test-minded reviewer who checks every spec sentence against the code"],
         "invest": ["a tracer who executes the code by hand on the failing inputs", "a hypothesis tester who rules out suspicious lines one by one"], "longdoc": ["a reader who extracts exactly the needed numbers with their source", "an arithmetic checker"], "contradict": ["a legal-minded reader who applies the rules to every memo in order", "a skeptic who looks for voided or draft memos"], "plan": ["a planner who reasons with parity / linear algebra over GF(2)", "a simulator who applies each press step by step"]}
def m_spec(task, A, N, **k):
    r = gen(f"Problem:\n{task['prompt'][:2500]}\n\nRate its difficulty as a single digit 1 (easy), 2 (medium) or 3 (hard).", A, 40, "low"); d = re.findall(r"[123]", r); size = {1: 2, 2: 3, 3: 4}[int(d[-1])] if d else 3; size = min(size, N)
    roles = (ROLES[task["cat"]] * 3)[:size]; xs = par([lambda ro=ro: gen(f"You are {ro}.\n\n{task['prompt']}", A) for ro in roles]); A.cands = list(xs); return pick(task, xs), xs[0]
def m_tree(task, A, N, **k):
    hyp = gen(f"Problem:\n{task['prompt'][:6000]}\n\nList {N} DIFFERENT hypotheses or solution strategies, one per line, numbered, each one sentence. Do not solve it.", A, 400, "low"); hs = [l for l in hyp.splitlines() if re.match(r"\s*\d", l)][:N] or [hyp[:300]]
    ex = par([lambda h=h: gen(f"{task['prompt']}\n\nFollow this strategy: {h}", A) for h in hs]); first = ex[0]; A.cands = list(ex)
    g = [good(task, e) for e in ex]
    if any(g): return next(e for e, x in zip(ex, g) if x), first
    sc = par([lambda e=e: gen(f"Problem:\n{task['prompt'][:6000]}\n\nCandidate:\n{e[-1500:]}\n\nScore 1-9 how likely it is fully correct. Reply with a single digit.", A, 40, "low") for e in ex]); sc = [int((re.findall(r"[1-9]", s) or ["1"])[-1]) for s in sc]
    top = sorted(range(len(ex)), key=lambda i: -sc[i])[:2]; ref = par([lambda i=i: gen(f"Problem:\n{task['prompt']}\n\nA candidate solution:\n{ex[i][-1800:]}\n\nVerify it carefully; if it has errors, fix them. {SUFFIX[task['kind']]}", A) for i in top])
    return pick(task, ref + [ex[i] for i in top]), first
def m_reflect(task, A, N, **k):
    t = gen(task["prompt"], A); first = t
    c = gen(f"Problem:\n{task['prompt']}\n\nYour previous answer:\n{t[-2500:]}\n\nReflect on your own answer: re-check each step and look for mistakes. Then state what is wrong, if anything.", A, 700)
    t2 = gen(f"Problem:\n{task['prompt']}\n\nYour previous answer:\n{t[-2000:]}\n\nYour self-review:\n{c[-700:]}\n\nGive your final, possibly corrected answer. {SUFFIX[task['kind']]}", A); return t2, first
def m_extended_hi(task, A, N, **k): t = gen(task["prompt"], A, 9000, "xhigh"); return t, t
METHODS = dict(reflect=m_reflect, extended_hi=m_extended_hi, single=m_single, extended=m_extended, repeat=m_repeat, parallel=m_parallel, bestofn=m_bestofn, genver=m_genver, debate=m_debate, hier=m_hier, hier_nover=m_hier_nover, specialists=m_spec, tree=m_tree)
# ---------------------------------------------------------------- drivers
rows = []; t0 = time.time()
if MODE == "tune":
    cats = X.get("CATS", ",".join(T.GENS)).split(","); ds = [int(v) for v in X.get("DS", "0,1,2").split(",")]; nper = int(X.get("NPER", "3")); eff = X.get("EFFORT", "medium"); mx = int(X.get("MAXNEW", "1800"))
    for cat in cats:
        for d in ds:
            for i in range(nper):
                task = T.prepare(T.make(cat, d, i, "tune")); A = Acct(); ts = time.time()
                try: txt = gen(task["prompt"], A, mx, eff); ok = bool(T.check(task, txt))
                except Exception as e: txt, ok = "ERR " + repr(e)[:80], False
                rows.append(dict(split="tune", cat=cat, d=d, i=i, effort=eff, correct=ok, tokens=A.tok, ptokens=A.ptok, wall_s=time.time() - ts, truncated=A.tok >= mx - 2)); print(cat, d, i, ok, A.tok, "%.0fs" % rows[-1]["wall_s"], flush=True)
else:
    meth = X["METHOD"]; N = int(X.get("N", "4")); probs = json.load(open(X["PROBLEMS"])); PAR = int(X.get("PAR", "1")); rl = threading.Lock()
    def one(cat, d, i):
        task = T.prepare(T.make(cat, d, i, "final")); A = Acct(); ts = time.time()
        try:
            fin, first = METHODS[meth](task, A, N); ok = bool(T.check(task, fin)); ok1 = bool(T.check(task, first)); cc = [bool(T.check(task, c)) for c in A.cands if c]
            sig = [str(behaviour(task, c)) for c in A.cands if c]
        except Exception as e: fin, ok, ok1, cc, sig = "ERR " + repr(e)[:100], False, False, [], []
        r = dict(split="final", method=meth, n=N, seed=SEED, par=PAR, cat=cat, d=d, i=i, correct=ok, first_correct=ok1, cand_correct=cc, cand_sig=sig, tokens=A.tok, ptokens=A.ptok, calls=A.calls, call_log=A.calls_log, wall_s=time.time() - ts)
        with rl:
            rows.append(r); open(OUT, "a").write(json.dumps(r) + "\n"); print(meth, cat, d, i, ok, ok1, A.tok, "%.0fs" % r["wall_s"], flush=True)
    q = queue.Queue(); [q.put(p) for p in probs]
    def worker():
        while True:
            try: c, d, i = q.get_nowait()
            except queue.Empty: return
            one(c, d, i)
    ths = [threading.Thread(target=worker) for _ in range(PAR)]; [t.start() for t in ths]; [t.join() for t in ths]
try: pr.stdin.close()
except Exception: pass
time.sleep(1); pr.terminate()
if MODE == "tune":
    with open(OUT, "a") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
print("done", len(rows), "problems", "acc %.3f" % (sum(r["correct"] for r in rows) / max(1, len(rows))), "total %.0fs" % (time.time() - t0))
