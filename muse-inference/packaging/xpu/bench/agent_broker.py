"""PrefixBroker: a scheduling layer above the batching worker (JSONL) that adds what the runtime does not do itself:
 * single-flight prefill: requests that arrive together and share a long common prefix with no cached checkpoint trigger ONE prefill of that prefix (a seed request with max_new_tokens=1),
   followers are released only when the seed finished and the worker's prefix cache holds the checkpoint;
 * hierarchical prefix registry: a prompt is matched against registered prefixes (longest first); prefixes of prefixes are seeded incrementally (parent -> child), so a 3-level tree costs each level once;
 * reference counting: every live agent holds a lease on its prefix; a prefix whose count drops to 0 is evictable (the worker's LRU may drop it; the broker forgets it so a later request re-seeds);
 * memory-aware admission: at most `max_active` agent requests run at once (token budget = max_active x per-agent tokens), the rest wait in FIFO order (logical parallelism > physical);
 * dynamic fork: fork(parent_prompt, suffix) = a new agent whose prompt extends an existing registered prefix, with no new prefill of the parent.
Worker protocol: {"op":"generate","request_id","session_id","prompt","max_new_tokens",...} -> {"request_id","token"}* then {"done":true,...}."""
import json, os, queue, subprocess, threading, time, hashlib
class Worker:
    def __init__(self, cmd, env, errfile):
        self.pr = subprocess.Popen(cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errfile, text=True, bufsize=1)
        self.ev = {}; self.lock = threading.Lock(); self.ready = threading.Event(); self.rid = 0
        threading.Thread(target=self._reader, daemon=True).start()
    def _reader(self):
        for ln in self.pr.stdout:
            try: m = json.loads(ln)
            except Exception: continue
            if m.get("ready"): self.ready.set(); continue
            with self.lock: q = self.ev.get(m.get("request_id"))
            if q is not None: q.put((time.time(), m))
    def generate(self, session_id, prompt, max_new, seed=1, stop=None, close=True, temperature=1.0, top_p=0.95, top_k=64):
        with self.lock: self.rid += 1; rid = self.rid; self.ev[rid] = queue.Queue()
        t0 = time.time(); self.pr.stdin.write(json.dumps(dict(op="generate", request_id=rid, session_id=session_id, prompt=prompt, max_new_tokens=max_new, temperature=temperature, top_p=top_p, top_k=top_k, seed=seed, stop=stop or ["<|eot|>"])) + "\n"); self.pr.stdin.flush()
        toks, t_first, done = [], None, {}
        while True:
            t, m = self.ev[rid].get(timeout=3600)
            if "token" in m:
                t_first = t_first or t; toks.append(m["token"])
            elif m.get("done") or "error" in m: done = m; break
        if close:
            with self.lock: self.rid += 1; r2 = self.rid; self.ev[r2] = queue.Queue()
            self.pr.stdin.write(json.dumps(dict(op="close", request_id=r2, session_id=session_id)) + "\n"); self.pr.stdin.flush(); self.ev[r2].get(timeout=600)
        return dict(text="".join(toks), ttft=(t_first or time.time()) - t0, wall=time.time() - t0, done=done)
def common_prefix_len(a, b):
    n = min(len(a), len(b)); i = 0
    while i < n and a[i] == b[i]: i += 1
    return i
class PrefixBroker:
    def __init__(self, worker, min_shared_chars=4000, max_active=8, window_s=0.05, single_flight=True):
        self.w = worker; self.min = min_shared_chars; self.sem = threading.Semaphore(max_active); self.window = window_s; self.sf = single_flight
        self.reg = {}            # prefix text -> dict(ready=Event, leases=int, seeded_at, key)
        self.lk = threading.Lock(); self.arrivals = []; self.stats = dict(seeds=0, seed_prefill_tokens=0, hits=0, admitted=0, waited_s=0.0, max_active_seen=0); self.active = 0; self.n_seed = 0
    def _match(self, prompt):
        best = None
        for p, e in self.reg.items():
            if prompt.startswith(p) and (best is None or len(p) > len(best)): best = p
        return best
    def _seed(self, prefix):
        with self.lk:
            if prefix in self.reg: return self.reg[prefix]
            e = dict(ready=threading.Event(), leases=0, key=hashlib.md5(prefix.encode()).hexdigest()[:8]); self.reg[prefix] = e; self.n_seed += 1; sid = f"seed{self.n_seed}"
        r = self.w.generate(sid, prefix, 1, seed=7); self.stats["seeds"] += 1; self.stats["seed_prefill_tokens"] += r["done"].get("prefilled_prompt_tokens", 0) or 0; e["ready"].set(); return e
    def submit(self, agent_id, prompt, max_new, seed=1, parent=None):
        """Run one agent request. Returns the worker result dict plus broker timing."""
        t_arr = time.time(); m = None
        if self.sf:
            with self.lk: self.arrivals.append((t_arr, prompt))
            time.sleep(self.window)                       # let simultaneous arrivals register
            with self.lk: peers = [p for t, p in self.arrivals if abs(t - t_arr) <= 2 * self.window + 0.5 and p is not prompt]
            m = self._match(prompt)
            cand = max((common_prefix_len(prompt, p) for p in peers), default=0)
            if cand >= self.min and (m is None or cand > len(m) + self.min):
                lead = min(peers + [prompt], key=lambda p: (p != prompt, p))  # deterministic leader choice not needed: the registry is keyed by prefix text
                cut = prompt[:cand]
                # snap to a line boundary so every peer produces the same text prefix
                nl = cut.rfind("\n"); cut = cut[: nl + 1] if nl > self.min else cut
                e = self._seed(cut); e["ready"].wait(); m = cut
            elif m is not None: self.reg[m]["ready"].wait()
        if m is not None:
            with self.lk: self.reg[m]["leases"] += 1; self.stats["hits"] += 1
        self.sem.acquire(); t_adm = time.time()
        with self.lk: self.active += 1; self.stats["admitted"] += 1; self.stats["waited_s"] += t_adm - t_arr; self.stats["max_active_seen"] = max(self.stats["max_active_seen"], self.active)
        try: r = self.w.generate(f"agent{agent_id}", prompt, max_new, seed=seed)
        finally:
            with self.lk:
                self.active -= 1
                if m is not None: self.reg[m]["leases"] -= 1
            self.sem.release()
        r["queued_s"] = t_adm - t_arr; r["ttft_total"] = (t_adm - t_arr) + r["ttft"]; r["prefix"] = None if m is None else self.reg[m]["key"]; return r
    def fork(self, agent_id, parent_prompt, suffix, max_new, seed=1):
        """Dynamic fork: the child extends an existing (registered or seeded) parent context; no new prefill of the parent."""
        return self.submit(agent_id, parent_prompt + suffix, max_new, seed=seed)
    def release_idle(self):
        with self.lk:
            for p in [p for p, e in self.reg.items() if e["leases"] <= 0 and e["ready"].is_set()]: del self.reg[p]
