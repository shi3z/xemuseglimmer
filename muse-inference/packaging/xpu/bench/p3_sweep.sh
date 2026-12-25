#!/bin/bash
# In-engine GEMM dispatch sweep: for each prefill chunk size N (= GEMM columns), E2E prefill time of the same prompt with the stock route vs the W4A8 route applied to
# one matrix class at a time (gate+up | down | attention q,k,v,o,gate), via p2_run.py (selection switched between requests in one resident process).
# usage: p3_sweep.sh <out.jsonl>    (GPU must be idle)
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; export MKLROOT=/data/xe2work/mkl-devel/opt/intel/oneapi/mkl/2026.2; cd /data/xe2work
OUT=$1; echo '[{"name":"none","rules":"none@0"},{"name":"gate+up","rules":"gate,up@*"},{"name":"down","rules":"down@*"},{"name":"attn","rules":"q,k,v,o,ag@*"}]' > r3/p2/sweep_cfgs.json
export GGML_SYCL_W4A8_MIN_N=1 W4MAXN=4096
for N in 1 8 16; do python3 $HOME/xemuseglimmer/muse-inference/packaging/xpu/p2_run.py /data/xe2work $OUT sweep1 r3/p2/sweep_cfgs.json $N 8; done
for N in 32 48 64 96 128 192 256 384 512 640; do python3 $HOME/xemuseglimmer/muse-inference/packaging/xpu/p2_run.py /data/xe2work $OUT sweep r3/p2/sweep_cfgs.json $N 8; done
for N in 1024 2048; do python3 $HOME/xemuseglimmer/muse-inference/packaging/xpu/p2_run.py /data/xe2work $OUT sweepL r3/p2/sweep_cfgs.json $N 8; done
