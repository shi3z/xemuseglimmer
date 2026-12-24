#!/bin/bash
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; export MKLROOT=/data/xe2work/mkl-devel/opt/intel/oneapi/mkl/2026.2
cd /data/xe2work; R=b7/examples/models/muse-glimmer-batching/muse_glimmer_batching_runner; BD=b7/executorch/backends/native/runtime/engine/ggml/ggml/backends; T=/home/shi3z/xemuseglimmer/muse-inference/tokenizers/glimmer_1_5/tokenizer.json
for ctx in 8k:9984 16k:18432 30k:30208; do k=${ctx%%:*}; ms=${ctx##*:}
 for cfg in "base GGML_SYCL_MKL_FA_MIN_Q=32" "minq8 GGML_SYCL_MKL_FA_MIN_Q=8" "dyn GGML_SYCL_MKL_FA_DYN_C=200000"; do set -- $cfg; tag=$1; shift
  for rep in 1 2; do
  r=$(env "$@" SPEC_TIMING=1 MUSE_WARMUP=1 MUSE_MAX_STEP_TOKENS=2048 PROMPT_FILE=r3/inc/A$k.txt timeout 900 $R -backend native -backend_dir $BD -pte model/native-int4/model.ptn -tokenizer $T -native_device sycl:1 -max_session_tokens $ms -max_new_tokens 128 -temperature 0 -dflash -dflash_draft model/native-int4/dflash2.ptn -dflash_n_draft 15 -prompt x 2>&1 >/dev/null | grep -E "^\[stats\]|verify ms" | grep -oE "decode_tok_s=[0-9.]+|ms/verify: n [0-9]+ pack\+begin [0-9.]+ forward\(issue\+sync\?\) [0-9.]+|completion_tokens=[0-9]+" | tr '\n' ' ')
  echo "$k $tag $r" >> r3/dyn.txt; done; done; done
echo DYN_DONE >> r3/dyn.txt
