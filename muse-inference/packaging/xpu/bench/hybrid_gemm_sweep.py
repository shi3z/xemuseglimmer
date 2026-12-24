#!/usr/bin/env python3
"""Phase 1 of the agent-hybrid experiment: Q4_K GEMM, three paths over N x real model shapes, total time (activation quantisation, correction, launches included).
 fused FP16 : engine's fused dequant-GEMM (ESIMD/XMX), forced for every N   (GGML_SYCL_XMX_MAX_COLS=4096)
 library    : Q4_K -> FP16 expansion + oneMKL GEMM, forced for every N       (GGML_SYCL_XMX_MAX_COLS=0)
 int8 DPAS  : exact W4A8 on the unchanged Q4_K weights (w4a8_dpas_bench, best of NB = 1, 2, 4 column blocks per thread)
usage: hybrid_gemm_sweep.py <wide_gemm_bench> <backend dir> <w4a8_dpas_bench> <out.jsonl> [reps]"""
import json, os, subprocess, sys
wide, bdir, w4, out = sys.argv[1:5]; reps = sys.argv[5] if len(sys.argv) > 5 else "11"
NS = [8, 16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 1024, 2048]
SHAPES = {"ffn_up_gate_6656x19968": (6656, 19968), "ffn_down_19968x6656": (19968, 6656), "q_6656x4096": (6656, 4096), "o_4096x6656": (4096, 6656), "kv_6656x256": (6656, 256)}
f = open(out, "a"); ns = ",".join(map(str, NS))
for sn, (K, M) in SHAPES.items():
    for var, env in (("fused_fp16", {"GGML_SYCL_XMX_MAX_COLS": "4096"}), ("library", {"GGML_SYCL_XMX_MAX_COLS": "0"})):
        e = dict(os.environ); e.update(env)
        r = subprocess.run([wide, bdir, "SYCL1", "q4_K", str(K), str(M), "0", ns, reps], env=e, capture_output=True, text=True)
        for l in r.stdout.splitlines():
            if l.startswith("{"):
                d = json.loads(l); f.write(json.dumps(dict(shape=sn, K=K, M=M, path=var, N=d["N"], ms=d["ms"], tflops=d["tflops"])) + "\n")
        f.flush(); print(sn, var, flush=True)
    for nb in (1, 2, 4):
        e = dict(os.environ); e["W4A8_TR"] = "1"
        r = subprocess.run([w4, "1", str(K), str(M), ns, str(nb), reps, "4"], env=e, capture_output=True, text=True)
        for l in r.stdout.splitlines():
            if l.startswith("{"):
                d = json.loads(l); f.write(json.dumps(dict(shape=sn, K=K, M=M, path=f"int8_dpas_nb{nb}", N=d["N"], ms=d["total_ms"], quant_ms=d["quant_ms"], tflops=d["total_tflops_eff"], rel_rmse_vs_int_ref=d["rel_rmse_gpu_vs_int_ref"], weights_unchanged=d["weights_unchanged"])) + "\n")
        f.flush(); print(sn, "int8 nb", nb, flush=True)
