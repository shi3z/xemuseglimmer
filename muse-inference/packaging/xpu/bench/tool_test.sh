#!/bin/bash
# Tool-call validity under the official sampling in one resident process per arm: 12 agent-style tool prompts x R repeats; the text of every request
# is printed (MUSE_LIST_PRINT) and scored by tool_stats.py. usage: tool_test.sh <work dir> <out dir> <repeats> <arms...>   arms: plain | delta | rs
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; export MKLROOT=/data/xe2work/mkl-devel/opt/intel/oneapi/mkl/2026.2
W=$1; O=$2; REP=$3; shift 3; cd $W; R=b7/examples/models/muse-glimmer-batching/muse_glimmer_batching_runner; BD=b7/executorch/backends/native/runtime/engine/ggml/ggml/backends; T=$HOME/xemuseglimmer/muse-inference/tokenizers/glimmer_1_5/tokenizer.json
SEQ=$(for r in $(seq 1 $REP); do for i in $(seq 0 11); do echo -n "r3/tool/p$i.txt "; done; done); FIRST=r3/tool/p0.txt
LIST=$(echo $SEQ | tr ' ' '\n' | tail -n +2 | paste -sd:)
for arm in ${ARMS_RUN:-plain delta rs}; do
  X=""; E="DFLASH_SAMPLE_DRAFT=0"; case $arm in delta|rs) X="-dflash -dflash_draft model/native-int4/dflash2.ptn -dflash_n_draft 7";; esac; [ $arm = rs ] && E="DFLASH_SAMPLE_DRAFT=1"
  env $E MUSE_LIST_PRINT=1 MUSE_WARMUP=1 MUSE_PROMPT_LIST=$LIST PROMPT_FILE=$FIRST timeout 7200 $R -backend native -backend_dir $BD -pte model/native-int4/model.ptn -tokenizer $T -native_device sycl:1 -max_session_tokens 2048 -max_new_tokens 60 -temperature 1.0 -top_p 0.95 -top_k 64 $X -prompt x 2>&1 >/dev/null | grep "^\[listtext" > $O/tool_$arm.txt
  echo "TOOL_DONE $arm $(wc -l < $O/tool_$arm.txt)" >> $O/progress.txt
done
