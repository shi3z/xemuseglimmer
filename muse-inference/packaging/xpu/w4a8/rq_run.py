import sys, json, subprocess, numpy as np
sys.path.insert(0, '/data/xe2work/r3'); sys.path.insert(0, '/home/shi3z/xemuseglimmer/muse-inference/packaging/xpu')
from q4k import dequant_q4k; import w4a8_requant as rq
K, M, Nx = 6656, 19968, 402; layer = sys.argv[1]; D = '/data/xe2work/r3/real'
W = dequant_q4k(open(f'{D}/up.{layer}.w', 'rb').read(), M, K); X = np.fromfile(f'{D}/up.{layer}.x', np.float32).reshape(Nx, K)
ref = X @ W.T
jobs = [("row_sym", K, True, 2, 8, "block"), ("row_sym", K, True, 2, 8, "token"), ("row_asym", K, False, 2, 8, "block"), ("row_asym", K, False, 2, 8, "token")]
for g in (256, 128, 64, 32): jobs += [(f"g{g}_asym", g, False, 0, g // 32, "block"), (f"g{g}_sym", g, True, 0, g // 32, "block")]
res = []
for name, grp, sym, mode, fg, act in jobs:
    u, s, z = rq.quant(W, grp, sym); pre = f'/data/xe2work/r3/rq_{name}'; rq.write(pre, u, s, z, grp)
    wq = rq.dequant(u, s, z, grp); weight_only = rq.metrics(X @ wq.T, ref)
    kmode = mode if mode == 0 else (2 if act == "token" else 1)
    for NB in (2,):
        out = f'/data/xe2work/r3/rq_out.f32'; r = {}
        for N in (512, 128, 1024, 2048):
            o = subprocess.run(['/data/xe2work/r3/w4a8_rq', '1', pre, f'{D}/up.{layer}.x', str(K), str(M), str(Nx), str(N), str(kmode), str(fg), str(NB), act, '7', out], capture_output=True, text=True)
            if o.returncode: r = {"error": o.stderr[-200:]}; break
            r[N] = json.loads(o.stdout)
        if "error" in r: print(name, act, r); continue
    o = subprocess.run(['/data/xe2work/r3/w4a8_rq', '1', pre, f'{D}/up.{layer}.x', str(K), str(M), str(Nx), '512', str(kmode), str(fg), '2', act, '1', out], capture_output=True, text=True)
    y = np.fromfile(out, np.float32).reshape(Nx, M)
    e = rq.metrics(y, ref); res.append(dict(name=name, group=grp, sym=sym, act=act, weight_only=weight_only, w4a8=e, perf={n: dict(total_ms=r[n]['total_ms'], tflops=r[n]['total_tflops_eff'], quant_ms=r[n]['quant_ms']) for n in r}))
    print(name, act, 'weight-only rel_rmse %.3e' % weight_only['rel_rmse'], '| W4A8 rel_rmse %.3e cos_min %.5f' % (e['rel_rmse'], e['cos_min']), '| ms', {n: r[n]['total_ms'] for n in r}, flush=True)
json.dump(res, open(f'/data/xe2work/r3/rq_results_{layer}.json', 'w'), indent=1)
