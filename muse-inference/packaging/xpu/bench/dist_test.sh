#!/bin/bash
# Real-model distribution test: N independent samples of the first 4 generated tokens from the SAME prefix under the official sampling, one resident process
# per arm (MUSE_PROMPT_LIST repeats the prompt N times, a new session each). Arms: plain | plain2 (noise floor) | delta (greedy draft) | rs (probabilistic draft).
# usage: dist_test.sh <work dir> <out dir> <prompt file> <tag> <N> <arms...>
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; export MKLROOT=/data/xe2work/mkl-devel/opt/intel/oneapi/mkl/2026.2
W=$1; O=$2; PF=$3; TAG=$4; N=$5; shift 5; cd $W; R=b7/examples/models/muse-glimmer-batching/muse_glimmer_batching_runner; BD=b7/executorch/backends/native/runtime/engine/ggml/ggml/backends; T=$HOME/xemuseglimmer/muse-inference/tokenizers/glimmer_1_5/tokenizer.json
LIST=$(for i in $(seq 1 $N); do echo -n "$PF:"; done | sed 's/:$//')
for arm in "$@"; do
  X=""; E="DFLASH_SAMPLE_DRAFT=0"
  case $arm in delta|rs) X="-dflash -dflash_draft model/native-int4/dflash2.ptn -dflash_n_draft 7";; esac
  [ $arm = rs ] && E="DFLASH_SAMPLE_DRAFT=1"
  env $E $DIST_EXTRA MUSE_LIST_PRINT=1 MUSE_WARMUP=1 MUSE_PROMPT_LIST=$LIST PROMPT_FILE=$PF timeout 7200 $R -backend native -backend_dir $BD -pte model/native-int4/model.ptn -tokenizer $T -native_device sycl:1 -max_session_tokens 2048 -max_new_tokens 4 -temperature 1.0 -top_p 0.95 -top_k 64 $X -prompt x 2>&1 >/dev/null | grep "^\[listtext" > $O/${TAG}_$arm.txt
  echo "ARM_DONE $arm $(wc -l < $O/${TAG}_$arm.txt)" >> $O/progress.txt
done
