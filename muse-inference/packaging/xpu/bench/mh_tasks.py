"""Hard, programmatically verifiable task generators for the multi-agent intelligence study (Round 10, Phase 2).
Every generator is deterministic in (kind, difficulty d, index i); `split` ('tune' | 'final') only changes the seed space, so tuning problems never appear in the final set.
Task dict: cat, prompt, kind ('int'|'code'|'files'|'moves'), answer / tests / checker data, plus `visible` info an agent may legitimately execute (examples or a simulator)."""
import random, re, subprocess, sys, tempfile, json, itertools, collections
SPLIT = {"tune": 1_000_000, "final": 2_000_000}
# ---------------------------------------------------------------- math
def m_count(r, d):
    N = [400, 900, 2000, 4000][d]; p = r.choice([3, 5, 7]); a = r.randrange(p); q = r.choice([4, 5, 6, 7]); s = r.randrange(q); t = r.choice([2, 3, 11])
    ans = sum(1 for n in range(1, N + 1) if n % p == a and sum(map(int, str(n))) % q == s and n % t != 0)
    return dict(prompt=f"Count the integers n with 1 <= n <= {N} such that (1) n mod {p} = {a}, (2) the sum of the decimal digits of n leaves remainder {s} when divided by {q}, and (3) n is NOT divisible by {t}. Show your work and end with the final count as a single integer.", answer=ans)
def m_recur(r, d):
    m = r.choice([97, 101, 103, 107, 109, 113]); c = r.randrange(1, 9); x = r.randrange(2, m - 1); k = [12, 20, 30, 45][d]; xs = [x]
    for _ in range(k): xs.append((xs[-1] ** 2 + c) % m)
    return dict(prompt=f"Define x_0 = {x} and x_(n+1) = (x_n^2 + {c}) mod {m}. Compute x_{k}. Show your work and end with the final value as a single integer.", answer=xs[k])
def m_comb(r, d):
    n = [6, 7, 8, 9][d]; forb = r.sample(range(1, n), 2 if d < 2 else 3); ans = sum(1 for p in itertools.permutations(range(n)) if all(p[i] != i for i in range(n)) and all(abs(p[i] - p[i + 1]) != 1 for i in range(n - 1)) and not any(p[f] == f + 1 or p[f] == f - 1 for f in forb)) if n <= 8 else None
    if ans is None:  # n=9: cheaper constraint set
        ans = sum(1 for p in itertools.permutations(range(n)) if all(p[i] != i for i in range(n)) and all(abs(p[i] - p[i + 1]) != 1 for i in range(n - 1)))
        return dict(prompt=f"How many permutations p of 0..{n - 1} (as a sequence p[0..{n - 1}]) satisfy: p[i] != i for every i, and |p[i] - p[i+1]| != 1 for every adjacent pair? Show your reasoning and end with a single integer.", answer=ans)
    return dict(prompt=f"How many permutations p of 0..{n - 1} satisfy: p[i] != i for every i; |p[i] - p[i+1]| != 1 for every adjacent pair; and for each position f in {sorted(forb)}, p[f] differs from f+1 and from f-1? Show your reasoning and end with a single integer.", answer=ans)
# ---------------------------------------------------------------- algorithm design (hidden tests) + recovery
def _rnd_list(r, n, lo, hi): return [r.randint(lo, hi) for _ in range(n)]
def _alg_specs():
    def lis_gap(k):
        def f(xs):
            best = {}
            res = 0
            for x in xs:
                v = 1 + max([l for y, l in best.items() if 0 < x - y <= k] + [0]); best[x] = max(best.get(x, 0), v); res = max(res, v)
            return res
        return f
    def coin_lim(coins):
        def f(t, cnt):
            INF = 10 ** 9; dp = [0] + [INF] * t
            for c, n in zip(coins, cnt):
                for _ in range(n):
                    for v in range(t, c - 1, -1): dp[v] = min(dp[v], dp[v - c] + 1)
            return dp[t] if dp[t] < INF else -1
        return f
    def edit_tr(s, t):
        n, m = len(s), len(t); D = [[0] * (m + 1) for _ in range(n + 1)]
        for i in range(n + 1): D[i][0] = i
        for j in range(m + 1): D[0][j] = j
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + (s[i - 1] != t[j - 1]))
                if i > 1 and j > 1 and s[i - 1] == t[j - 2] and s[i - 2] == t[j - 1]: D[i][j] = min(D[i][j], D[i - 2][j - 2] + 1)
        return D[n][m]
    def sched(jobs):
        jobs = sorted(jobs, key=lambda j: j[1]); import bisect; ends = [j[1] for j in jobs]; dp = [0] * (len(jobs) + 1)
        for i, (s, e, w) in enumerate(jobs, 1): dp[i] = max(dp[i - 1], dp[bisect.bisect_right(ends, s, 0, i - 1)] + w)
        return dp[-1]
    def min_win(s, t):
        need = collections.Counter(t); best = ""; 
        for i in range(len(s)):
            c = collections.Counter()
            for j in range(i, len(s)):
                c[s[j]] += 1
                if all(c[k] >= v for k, v in need.items()):
                    if not best or j - i + 1 < len(best): best = s[i:j + 1]
                    break
        return best
    def max_sub_nonadj_k(xs, k):
        n = len(xs); NEG = -10 ** 9; dp = [[NEG] * (k + 1) for _ in range(n + 2)]
        for i in range(n + 2): dp[i][0] = 0
        for i in range(1, n + 1):
            for j in range(1, k + 1): dp[i][j] = max(dp[i - 1][j], (dp[i - 2][j - 1] if i >= 2 else (0 if j == 1 else NEG)) + xs[i - 1])
        return dp[n][k] if dp[n][k] > NEG // 2 else None
    return lis_gap, coin_lim, edit_tr, sched, min_win, max_sub_nonadj_k
LIS, COIN, EDIT, SCHED, MINWIN, NONADJ = _alg_specs()
def a_make(r, d):
    kind = r.choice(["lis", "coin", "edit", "sched", "minwin", "nonadj"])
    if kind == "lis":
        k = r.randint(1, 4); f = LIS(k); gen = lambda: (_rnd_list(r, r.randint(0, 12), 0, 14),); name, sig = "lis_gap", "lis_gap(xs)"
        desc = f"return the length of the longest strictly increasing subsequence of the integer list xs in which every two consecutive chosen elements differ by AT MOST {k} (value difference y - x between 1 and {k}); the empty list gives 0"
    elif kind == "coin":
        coins = sorted(r.sample([1, 2, 3, 5, 7, 9, 10], 3)); f = COIN(coins); gen = lambda: (r.randint(0, 30), [r.randint(0, 3) for _ in coins]); name, sig = "coin_lim", "coin_lim(t, cnt)"
        desc = f"return the minimum number of coins needed to pay exactly t, where the coin denominations are {coins} and cnt[i] is the number of available coins of denomination {coins}[i] (cnt has the same order); return -1 if impossible"
    elif kind == "edit":
        f = EDIT; al = "abc"; gen = lambda: ("".join(r.choice(al) for _ in range(r.randint(0, 7))), "".join(r.choice(al) for _ in range(r.randint(0, 7)))); name, sig = "edit_tr", "edit_tr(s, t)"
        desc = "return the Damerau-Levenshtein style edit distance between strings s and t where insertion, deletion, substitution and the swap of two ADJACENT characters each cost 1 (optimal string alignment distance)"
    elif kind == "sched":
        f = SCHED; gen = lambda: ([(lambda s: (s, s + r.randint(1, 5), r.randint(1, 9)))(r.randint(0, 12)) for _ in range(r.randint(0, 8))],); name, sig = "sched", "sched(jobs)"
        desc = "given jobs as (start, end, weight) tuples (half-open intervals [start,end), jobs that only touch at an endpoint do not overlap), return the maximum total weight of a set of pairwise non-overlapping jobs"
    elif kind == "minwin":
        f = MINWIN; gen = lambda: ("".join(r.choice("abcd") for _ in range(r.randint(0, 12))), "".join(r.choice("abcd") for _ in range(r.randint(0, 3)))); name, sig = "min_win", "min_win(s, t)"
        desc = "return the shortest contiguous substring of s that contains every character of t with multiplicity (as a multiset); if several have the same length return the leftmost; return '' if none exists (an empty t gives '')"
    else:
        f = NONADJ; gen = lambda: (_rnd_list(r, r.randint(0, 9), -5, 9), r.randint(0, 4)); name, sig = "max_sub_nonadj_k", "max_sub_nonadj_k(xs, k)"
        desc = "choose exactly k elements of xs, no two at adjacent indices, to maximise their sum; return that maximum sum, or None if it is impossible (k = 0 gives 0)"
    tests = []
    for _ in range(14):
        a = gen(); tests.append((a, f(*a)))
    ex = tests[:2]; hidden = tests[2:]
    exs = "; ".join(f"{name}({', '.join(repr(x) for x in a)}) == {v!r}" for a, v in ex)
    return dict(prompt=f"Write a Python function `{sig}` that will {desc}. Examples: {exs}. Reply with the complete function in one ```python code block (no tests, no prints). Your function is graded on 12 hidden test cases including edge cases.", name=name, visible=ex, tests=ex + hidden, kind="code")
# ---------------------------------------------------------------- multi-file fix
def f_files(r, d):
    rate = r.choice([5, 8, 12]); unit = r.choice([10, 100]); disc = r.choice([10, 15, 20]); thr = r.choice([3, 4, 5]); fee = r.choice([2, 3, 5])
    cfg = f"RATE_PERCENT = {rate}\nUNIT = {unit}\nBULK_THRESHOLD = {thr}\nBULK_DISCOUNT_PERCENT = {disc}\nSHIPPING_FEE = {fee}\n"
    util = "def pct(amount, percent):\n    return amount * percent // 100\n\ndef to_units(cents):\n    return cents / UNIT\n".replace("UNIT", "config.UNIT")
    util = "import config\n\n" + util
    price = "import config, util\n\ndef line_total(price_cents, qty):\n    total = price_cents * qty\n    if qty > config.BULK_THRESHOLD:\n        total -= util.pct(total, config.BULK_DISCOUNT_PERCENT)\n    return total\n\ndef order_total(lines):\n    sub = sum(line_total(p, q) for p, q in lines)\n    tax = util.pct(sub, config.RATE_PERCENT)\n    return sub + tax + config.SHIPPING_FEE\n"
    report = "import price, util\n\ndef summary(lines):\n    t = price.order_total(lines)\n    return {'cents': t, 'units': util.to_units(t)}\n"
    # correct semantics: bulk when qty >= threshold, shipping not charged on empty order, units = cents / UNIT as float rounded to 2 decimals
    bugs = r.sample(["bulk", "empty", "round"], 1 + (d >= 1) + (d >= 2))
    ref_price = price.replace("qty > config.BULK_THRESHOLD", "qty >= config.BULK_THRESHOLD").replace("return sub + tax + config.SHIPPING_FEE", "return 0 if not lines else sub + tax + config.SHIPPING_FEE")
    ref_report = report.replace("util.to_units(t)", "round(util.to_units(t), 2)")
    cur_price = price; cur_report = report
    if "bulk" not in bugs: cur_price = cur_price.replace("qty > config.BULK_THRESHOLD", "qty >= config.BULK_THRESHOLD")
    if "empty" not in bugs: cur_price = cur_price.replace("return sub + tax + config.SHIPPING_FEE", "return 0 if not lines else sub + tax + config.SHIPPING_FEE")
    if "round" not in bugs: cur_report = ref_report
    files = {"config.py": cfg, "util.py": util, "price.py": cur_price, "report.py": cur_report}; ref = {"price.py": ref_price, "report.py": ref_report}
    cases = [[(200, thr), (50, 1)], [(300, thr - 1)], [], [(333, thr + 2), (101, 3)], [(999, 1)]]
    tests = "import json,sys\nsys.path.insert(0,'.')\nimport report\nout=[]\nfor lines in " + repr(cases) + ":\n    out.append(report.summary(lines))\nprint(json.dumps(out))\n"
    return dict(kind="files", files=files, ref=ref, tests=tests, cases=cases, nbugs=len(bugs))
def f_prompt(t):
    listing = "\n\n".join(f"### {n}\n```python\n{s}```" for n, s in t["files"].items())
    spec = "Specification: bulk discount applies when the quantity is AT LEAST the bulk threshold; an empty order costs 0 (no shipping fee); the 'units' value is the total in cents divided by UNIT as a float rounded to 2 decimals; all money arithmetic otherwise uses integer cents."
    return f"A small package has four files. The test-suite output for the specification below fails. Find ALL defects (they may be in different files) and reply with the corrected complete contents of every file you change, each in its own ```python block preceded by a line `### <filename>`.\n\n{spec}\n\n{listing}"
# ---------------------------------------------------------------- bug investigation with distractors (answer = defective line number)
def b_invest(r, d):
    n = [8, 11, 14][d]; names = ["a", "b", "c", "n", "k", "t"]; lines = ["def f(xs, k):", "    total = 0", "    best = 0", "    for i, x in enumerate(xs):"]
    body = ["        if x % 2 == 0:", "            total += x", "        else:", "            total -= 1", "        if total > best:", "            best = total", "        if i >= k:", "            total -= xs[i - k] if xs[i - k] % 2 == 0 else -1"]
    lines += body; lines += ["    return best"]
    code_ref = "\n".join(lines)
    ns = {}; 
    # introduce a single bug by mutating one candidate line
    muts = [("total += x", "total += x + 1"), ("total -= 1", "total -= 2"), ("best = total", "best = total + 1"), ("if i >= k:", "if i > k:"), ("total -= xs[i - k] if xs[i - k] % 2 == 0 else -1", "total -= xs[i - k]"), ("if x % 2 == 0:", "if x % 2 == 1:"), ("total = 0", "total = 1")]
    r.shuffle(muts); bug = None
    for old, new in muts:
        idx = [i for i, l in enumerate(lines) if l.strip() == old]
        if not idx: continue
        cand = list(lines); cand[idx[0]] = cand[idx[0]].replace(old, new); ln = idx[0] + 1
        def run(src, args):
            loc = {}; exec(src, loc); return loc["f"](*args)
        ins = [([r.randint(0, 9) for _ in range(r.randint(6, 10))], r.randint(1, 3)) for _ in range(8)]
        outs = [(a, run(code_ref, a), run("\n".join(cand), a)) for a in ins]; outs = [o for o in outs if o[1] != o[2]][:3]
        if outs: bug = cand; break
    if bug is None: raise RuntimeError("no distinguishing mutation")
    numbered = "\n".join(f"{i + 1}: {l}" for i, l in enumerate(bug))
    obs = "\n".join(f"f({a[0]}, {a[1]}) returned {w} but the expected value is {e}" for a, e, w in outs)
    return dict(prompt=f"The following function has exactly ONE defective line (the original line was changed). Several lines look suspicious but only one is wrong.\n\n{numbered}\n\nObserved failures:\n{obs}\n\nWhat is the line number of the defective line? Reason carefully, then end with the line number as a single integer.", answer=ln, kind="int", visible=None)
# ---------------------------------------------------------------- long text multi-fact synthesis with distractors
FILL = ("The committee reviewed the quarterly logistics report and noted that regional deliveries were stable. Staff schedules were adjusted for the holiday period, and the warehouse "
        "inventory audit found only minor discrepancies. Maintenance of the loading docks continues as planned, and training sessions for new drivers were held twice this month. ")
def l_multi(r, d):
    k = [3, 4, 5, 6, 8, 10][d]; names = r.sample(["Arden", "Brill", "Corva", "Dunmore", "Elmsby", "Farrow", "Gantry", "Hollin", "Iverby", "Jessop"], 10)
    vals = {n: dict(stock=r.randint(20, 99), cost=r.randint(2, 9), loss=r.randint(1, 9)) for n in names}
    facts = []
    for n, v in vals.items():
        facts.append(f"Depot {n} holds {v['stock']} crates."); facts.append(f"Depot {n} pays {v['cost']} credits to move one crate."); facts.append(f"Depot {n} loses {v['loss']} crates in transit per audit.")
    r.shuffle(facts); docs = []
    for i in range(0, len(facts), 3): docs.append(f"[Report {i // 3 + 1}] " + FILL * r.randint(3, 6) + " " + " ".join(facts[i:i + 3]) + " " + FILL * r.randint(2, 5))
    pick = r.sample(names, k)
    q_total = sum((vals[n]["stock"] - vals[n]["loss"]) * vals[n]["cost"] for n in pick)
    return dict(prompt="\n\n".join(docs) + f"\n\nQuestion: For each of the depots {', '.join(pick)}, compute (crates held minus crates lost in transit) multiplied by the credits per crate; then add the results of these depots. Answer with a single integer.", answer=q_total, kind="int")
# ---------------------------------------------------------------- contradictory sources
def c_verify(r, d):
    items = r.sample(["bolt-A", "bolt-B", "gear-C", "valve-D", "seal-E", "pump-F"], 4); price = {i: r.randint(10, 90) for i in items}; docs = []; log = [(0, "base", i, price[i]) for i in items]
    docs.append("[Memo 1, dated 2020-01-10, Purchasing] Price list: " + "; ".join(f"{i} = {price[i]}" for i in items) + ".")
    n_rev = 2 + d
    for k in range(n_rev):
        i = r.choice(items); newp = r.randint(10, 90); auth = r.choice(["Purchasing", "Finance", "Audit"]); date = f"2020-0{2 + k}-1{k}"
        kind = r.choice(["revise", "revise", "draft", "retract"])
        if kind == "revise": docs.append(f"[Memo {k + 2}, dated {date}, {auth}] Effective immediately {i} costs {newp}."); log.append((k + 1, auth, i, newp))
        elif kind == "draft": docs.append(f"[Memo {k + 2}, dated {date}, {auth}] DRAFT, not approved: {i} might cost {newp}.")
        else:
            prev = [l for l in log if l[2] == i and l[0] > 0]
            if prev: docs.append(f"[Memo {k + 2}, dated {date}, {auth}] Memo {prev[-1][0] + 1} is retracted and void."); log.remove(prev[-1])
            else: docs.append(f"[Memo {k + 2}, dated {date}, {auth}] Note: no changes to prices this period.")
    cur = {i: price[i] for i in items}
    for _, _, i, p in sorted(log, key=lambda l: l[0]): cur[i] = p
    qs = r.sample(items, 3); ans = sum(cur[i] for i in qs)
    r.shuffle(docs[1:]) if False else None
    return dict(prompt="\n\n".join(docs) + f"\n\nRules: memos are applied in order of their number; a DRAFT has no effect; a retracted memo is void (the price it set is ignored, the previous valid price applies). What is the total current price of {', '.join(qs)}? Answer with a single integer.", answer=ans, kind="int")
def c_chain(r, d):
    items = r.sample(["bolt-A", "bolt-B", "gear-C", "valve-D", "seal-E", "pump-F"], 5); price = {i: r.randint(20, 90) for i in items}; docs = [f"[Memo 1, Purchasing] Price list: " + "; ".join(f"{i} = {price[i]}" for i in items) + "."]
    ops = [("set", i, price[i], None) for i in items]; memo_ops = {1: list(range(len(items)))}; void = set()
    n = 5 + 2 * (d - 3)
    for k in range(2, n + 2):
        kind = r.choice(["add", "add", "set", "match", "draft", "retract"]); i = r.choice(items); j = r.choice([x for x in items if x != i])
        if kind == "add": dl = r.randint(2, 15) * r.choice([1, -1]); docs.append(f"[Memo {k}, Finance] Adjust {i} by {dl:+d}."); ops.append(("add", i, dl, k)); memo_ops[k] = [len(ops) - 1]
        elif kind == "set": v = r.randint(20, 90); docs.append(f"[Memo {k}, Purchasing] {i} is now priced at {v}."); ops.append(("set", i, v, k)); memo_ops[k] = [len(ops) - 1]
        elif kind == "match": docs.append(f"[Memo {k}, Audit] {i} is priced the same as {j} is priced at the time this memo is applied."); ops.append(("match", i, j, k)); memo_ops[k] = [len(ops) - 1]
        elif kind == "draft": docs.append(f"[Memo {k}, Finance] DRAFT, not approved: {i} might be set to {r.randint(20, 90)}.")
        else:
            tgt = r.choice([m for m in memo_ops if m > 1] or [None])
            if tgt is None: docs.append(f"[Memo {k}, Audit] Note: nothing to report."); continue
            docs.append(f"[Memo {k}, Audit] Memo {tgt} is retracted and void."); void.add(tgt)
    cur = {}
    for idx, (op, i, v, k) in enumerate(ops):
        if k is not None and k in void: continue
        if op == "set": cur[i] = v
        elif op == "add": cur[i] += v
        else: cur[i] = cur[v]
    qs = r.sample(items, 3)
    return dict(prompt="\n\n".join(docs) + f"\n\nRules: memos apply strictly in the order of their numbers; a DRAFT has no effect; a retracted memo is void as if it had never been issued (later memos are still applied normally, on the prices that result). What is the total current price of {', '.join(qs)}? Answer with a single integer.", answer=sum(cur[i] for i in qs), kind="int")
# ---------------------------------------------------------------- planning (lights-out; verified by simulator)
def p_lights(r, d):
    n = [3, 4, 4][d]; base = [[0] * n for _ in range(n)]
    def press(g, i, j):
        for a, b in ((i, j), (i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
            if 0 <= a < n and 0 <= b < n: g[a][b] ^= 1
    k = [3, 4, 6][d]; moves = r.sample([(i, j) for i in range(n) for j in range(n)], k); g = [row[:] for row in base]
    for m in moves: press(g, *m)
    if not any(map(any, g)): return p_lights(r, d)
    grid = "\n".join("".join("#" if c else "." for c in row) for row in g)
    return dict(prompt=f"Lights-out on a {n}x{n} board ('#' = on, '.' = off, rows top to bottom, columns left to right, 0-indexed). Pressing cell (row, col) toggles that cell and its up/down/left/right neighbours (those that exist). Turn ALL lights off.\n\n{grid}\n\nList the cells to press, one per line as `row col` (no cell should be pressed twice), after your reasoning, inside a final ```moves code block.", kind="moves", grid=g, n=n)
GENS = {"math": [m_count, m_recur, m_comb], "algo": [a_make], "files": [f_files], "invest": [b_invest], "longdoc": [l_multi], "contradict": [c_verify], "plan": [p_lights]}
def make(cat, d, i, split="final"):
    r = random.Random(SPLIT[split] + hash(cat) % 997 * 100 + d * 10_000 + i) if False else random.Random(f"{split}/{cat}/{d}/{i}")
    g = GENS[cat][i % len(GENS[cat])]
    if cat == 'contradict' and d >= 3: g = c_chain
    t = g(r, d); t.update(cat=cat, d=d, i=i, split=split, kind=t.get("kind", "int"))
    if cat == "files": t["prompt"] = f_prompt(t)
    return t
# ---------------------------------------------------------------- checking
def _run(prog, d, timeout=15):
    open(f"{d}/m.py", "w").write(prog)
    try: p = subprocess.run([sys.executable, "-I", f"{d}/m.py"], capture_output=True, text=True, timeout=timeout, cwd=d); return p.stdout
    except Exception: return ""
def run_code_tests(src, name, tests):
    prog = src + "\nimport json\nres=[]\n" + "".join(f"try:\n    res.append({name}(*{a!r}) == {e!r})\nexcept Exception:\n    res.append(False)\n" for a, e in tests) + "print(json.dumps(res))\n"
    with tempfile.TemporaryDirectory() as d:
        o = _run(prog, d)
        try: return json.loads(o.strip().splitlines()[-1])
        except Exception: return None
def code_blocks(t): return re.findall(r"```(?:python|py)?\n(.*?)```", t, re.S)
def last_int(t):
    v = re.findall(r"-?\d[\d,]*", t.replace("*", "").replace("`", "")); return int(v[-1].replace(",", "")) if v else None
def parse_files(text, files):
    out = {}
    for m in re.finditer(r"###\s*([\w./]+\.py)\s*\n+```(?:python|py)?\n(.*?)```", text, re.S): out[m[1].strip()] = m[2]
    return out
def run_files(t, upd):
    allf = dict(t["files"]); allf.update({k: v for k, v in upd.items() if k in allf})
    with tempfile.TemporaryDirectory() as d:
        for n, s in allf.items(): open(f"{d}/{n}", "w").write(s)
        o = _run(t["tests"], d)
    try: return json.loads(o.strip().splitlines()[-1])
    except Exception: return None
def files_expected(t):
    with tempfile.TemporaryDirectory() as d:
        for n, s in {**t["files"], **t["ref"]}.items(): open(f"{d}/{n}", "w").write(s)
        o = _run(t["tests"], d)
    return json.loads(o.strip().splitlines()[-1])
def apply_moves(t, text):
    m = re.findall(r"```moves\n(.*?)```", text, re.S)
    if not m: return None
    g = [row[:] for row in t["grid"]]; n = t["n"]; seen = set()
    for ln in m[-1].strip().splitlines():
        v = re.findall(r"\d+", ln)
        if len(v) != 2: continue
        i, j = int(v[0]), int(v[1])
        if not (0 <= i < n and 0 <= j < n): return None
        for a, b in ((i, j), (i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
            if 0 <= a < n and 0 <= b < n: g[a][b] ^= 1
    return g
def check(t, text):
    k = t["kind"]
    if k == "int": return last_int(text) == t["answer"]
    if k == "code":
        bl = code_blocks(text)
        if not bl: return False
        r = run_code_tests(bl[-1], t["name"], t["tests"]); return r is not None and len(r) == len(t["tests"]) and all(r)
    if k == "files":
        r = run_files(t, parse_files(text, t["files"])); return r is not None and r == t["expected"]
    if k == "moves":
        g = apply_moves(t, text); return g is not None and not any(map(any, g))
    return False
def prepare(t):
    if t["kind"] == "files": t["expected"] = files_expected(t)
    return t
def visible_feedback(t, text):
    """What an agent may legitimately observe without the hidden answer: example tests (code), the simulator (moves), the test-suite stdout vs spec is NOT given. Returns (ok, message) or None if the task has no executable check."""
    k = t["kind"]
    if k == "code":
        bl = code_blocks(text)
        if not bl: return False, "no code block found"
        r = run_code_tests(bl[-1], t["name"], t["visible"])
        if r is None: return False, "the code failed to run (syntax or runtime error)"
        bad = [i for i, v in enumerate(r) if not v]; return (not bad), ("all given examples pass" if not bad else f"example #{bad[0] + 1} fails")
    if k == "moves":
        g = apply_moves(t, text)
        if g is None: return False, "no valid ```moves block"
        left = sum(map(sum, g)); return left == 0, ("board is all off" if left == 0 else "after your moves this board remains:\n" + "\n".join("".join("#" if c else "." for c in row) for row in g))
    return None
