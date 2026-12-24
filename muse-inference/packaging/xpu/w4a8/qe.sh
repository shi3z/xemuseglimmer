#!/bin/bash
# usage: qe.sh <name> [env assignments...]  -> r3/qe/<name>.bin (LOGIT_DUMP) , <name>.out, <name>.err
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; export MKLROOT=/data/xe2work/mkl-devel/opt/intel/oneapi/mkl/2026.2
cd /data/xe2work; R=b7/examples/models/muse-glimmer-batching/muse_glimmer_batching_runner; BD=b7/executorch/backends/native/runtime/engine/ggml/ggml/backends; T=/home/shi3z/xemuseglimmer/muse-inference/tokenizers/glimmer_1_5/tokenizer.json
name=$1; shift
LIST=$(ls r3/qe/prose*.txt r3/qe/code*.txt r3/qe/json*.txt r3/qe/math*.txt | paste -sd:)
env "$@" GGML_SYCL_CVT_CACHE=0 MUSE_WARMUP=1 MUSE_MAX_STEP_TOKENS=2048 MUSE_PROMPT_LIST=$LIST PROMPT_FILE=r3/qe/prose0.txt LOGIT_DUMP=r3/qe/$name.bin timeout 3000 $R -backend native -backend_dir $BD -pte model/native-int4/model.ptn -tokenizer $T -native_device sycl:1 -max_session_tokens 3584 -max_sessions 8 -max_new_tokens 16 -temperature 0 -prompt x > r3/qe/$name.out 2> r3/qe/$name.err
echo "$name done $(grep -c '^\[list' r3/qe/$name.err) $(ls -la r3/qe/$name.bin | awk '{print $5}')"
