#!/bin/bash
# draft-length policy x context x (greedy | official sampling); GGML_SYCL_MKL_FA_MIN_Q=12
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; export MKLROOT=/data/xe2work/mkl-devel/opt/intel/oneapi/mkl/2026.2
cd /data/xe2work; R=b7/examples/models/muse-glimmer-batching/muse_glimmer_batching_runner; BD=b7/executorch/backends/native/runtime/engine/ggml/ggml/backends; T=/home/shi3z/xemuseglimmer/muse-inference/tokenizers/glimmer_1_5/tokenizer.json
out=r3/dd.txt; : > $out
for ctx in 2k:4096 8k:9984 16k:18432 30k:30208; do k=${ctx%%:*}; ms=${ctx##*:}
 for mode in greedy sampled; do if [ $mode = sampled ]; then S="-temperature 1.0 -top_p 0.95 -top_k 64"; else S="-temperature 0"; fi
  for pol in nd7 nd15 adaptive; do case $pol in nd7) nd=7; E="";; nd15) nd=15; E="";; adaptive) nd=15; E="DFLASH_ADAPTIVE=1";; esac
   o=$(env $E GGML_SYCL_MKL_FA_MIN_Q=12 SPEC_TIMING=1 MUSE_WARMUP=1 MUSE_MAX_STEP_TOKENS=2048 PROMPT_FILE=r3/inc/A$k.txt timeout 900 $R -backend native -backend_dir $BD -pte model/native-int4/model.ptn -tokenizer $T -native_device sycl:1 -max_session_tokens $ms -max_new_tokens 256 $S -dflash -dflash_draft model/native-int4/dflash2.ptn -dflash_n_draft $nd -prompt x 2>&1 >/dev/null | grep -E "^\[stats\]|verify ms")
   echo "$k $mode $pol $(echo "$o" | grep -oE 'decode_tok_s=[0-9.]+|completion_tokens=[0-9]+|verify: n [0-9]+' | tr '\n' ' ')" >> $out
 done; done; done
echo DD_DONE >> $out
