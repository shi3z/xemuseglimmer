#!/usr/bin/env python3
"""Sweep wide_gemm_bench over weight type x shape x variant. Output: JSON lines.

Usage: wide_gemm_sweep.py <bench binary> <backend dir> <device> <out.jsonl> [reps]
Variants (env / chunk): library = fused path capped at 80 columns, wider N use fp16 expansion + oneMKL (the engine's default);
fused_grf* = fused XMX path allowed for any N (wide N run as repeated <=64 column launches), GRF forced to 128/256 or default;
split_cK_grf* = N cut into ceil(N/K) separate K-column mul_mats (weights re-read per piece).
"""
import json, subprocess, sys, os
exe, bdir, dev, out = sys.argv[1:5]
reps = sys.argv[5] if len(sys.argv) > 5 else "15"
NS = "8,16,24,32,48,64,80,96,128,192,256,512,1024"
SHAPES = {"ffn_up_6656x19968": (6656, 19968), "ffn_down_19968x6656": (19968, 6656), "attn_6656x4096": (6656, 4096)}
BIG = {"GGML_SYCL_XMX_MAX_COLS": "4096"}
VARIANTS = {
    "library": ({}, 0),
    "fused_default": (BIG, 0),
    "fused_grf128": ({**BIG, "GGML_SYCL_XMX_GRF": "128"}, 0),
    "fused_grf256": ({**BIG, "GGML_SYCL_XMX_GRF": "256"}, 0),
    "split_c16_grf128": ({**BIG, "GGML_SYCL_XMX_GRF": "128"}, 16),
    "split_c32_grf128": ({**BIG, "GGML_SYCL_XMX_GRF": "128"}, 32),
    "split_c32_grf256": ({**BIG, "GGML_SYCL_XMX_GRF": "256"}, 32),
}
f = open(out, "a")
for t in ("q4_K", "q6_K"):
    for sn, (K, M) in SHAPES.items():
        for vn, (env, chunk) in VARIANTS.items():
            e = dict(os.environ); e.update(env)
            r = subprocess.run([exe, bdir, dev, t, str(K), str(M), str(chunk), NS, reps], env=e, capture_output=True, text=True)
            ok = 0
            for line in r.stdout.splitlines():
                if line.startswith("{"):
                    d = json.loads(line); d.update(shape=sn, variant=vn); f.write(json.dumps(d) + "\n"); ok += 1
            f.flush()
            print(t, sn, vn, ok, "rows", ("" if ok else r.stderr[-200:]), flush=True)
