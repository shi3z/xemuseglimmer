#!/bin/bash
# usage: ndraft_sweep.sh <work dir> <out.txt> <prompt kind: A (corpus prose) | code>
# DFlash greedy decode, n_draft x context; one line per run: ctx n_draft tok/s tokens verifies verify_fwd_ms decode_ms
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; export MKLROOT=/data/xe2work/mkl-devel/opt/intel/oneapi/mkl/2026.2
W=$1; out=$2; kind=${3:-A}; cd $W; R=b7/examples/models/muse-glimmer-batching/muse_glimmer_batching_runner; BD=b7/executorch/backends/native/runtime/engine/ggml/ggml/backends; T=$HOME/xemuseglimmer/muse-inference/tokenizers/glimmer_1_5/tokenizer.json
for ctx in 8k:9984 16k:18432 30k:30208; do k=${ctx%%:*}; ms=${ctx##*:}
 for nd in ${NDS:-3 5 7 9 11 15}; do for rep in $(seq 1 ${REPS:-2}); do
  o=$(SPEC_TIMING=1 MUSE_WARMUP=1 MUSE_MAX_STEP_TOKENS=2048 PROMPT_FILE=r3/inc/$kind$k.txt timeout 900 $R -backend native -backend_dir $BD -pte model/native-int4/model.ptn -tokenizer $T -native_device sycl:1 -max_session_tokens $ms -max_new_tokens 160 -temperature ${TEMP:-0} -dflash -dflash_draft model/native-int4/dflash2.ptn -dflash_n_draft $nd -prompt x 2>&1 >/dev/null | grep -E "^\[stats\]|verify ms")
  tps=$(echo "$o" | grep -oE "decode_tok_s=[0-9.]+" | cut -d= -f2); tok=$(echo "$o" | grep -oE "completion_tokens=[0-9]+" | cut -d= -f2); dm=$(echo "$o" | grep -oE "decode_ms=[0-9.]+" | cut -d= -f2)
  nv=$(echo "$o" | grep -oE "verify: n [0-9]+" | awk '{print $3}'); fw=$(echo "$o" | grep -oE "issue\+sync\?\) [0-9.]+" | awk '{print $2}')
  echo "$k $nd $tps $tok $nv $fw $dm" >> $out; done; done; done
echo SWEEP_DONE >> $out
