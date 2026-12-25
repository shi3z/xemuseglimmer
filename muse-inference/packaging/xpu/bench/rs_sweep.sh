#!/bin/bash
# Sampled-draft (q-weighted rejection sampling) vs greedy-delta draft under the official sampling (T=1, top_p 0.95, top_k 64).
# usage: rs_sweep.sh <work dir> <out.txt> "<prompt files>" "<n_draft list>" "<mode list>" [reps]
# mode: delta | rs@<q_temp>  (rs = DFLASH_SAMPLE_DRAFT=1 DFLASH_Q_TEMP=<q_temp>); one line per run:
#   tag nd mode rep tok/s tokens proposed accepted verifies verify_fwd_ms propose_ms accept_ms
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; export MKLROOT=/data/xe2work/mkl-devel/opt/intel/oneapi/mkl/2026.2
W=$1; out=$2; cd $W; R=b7/examples/models/muse-glimmer-batching/muse_glimmer_batching_runner; BD=b7/executorch/backends/native/runtime/engine/ggml/ggml/backends; T=$HOME/xemuseglimmer/muse-inference/tokenizers/glimmer_1_5/tokenizer.json
for pf in $3; do tag=$(basename $pf .txt); ms=${MS:-4096}; case $tag in A8k) ms=9984;; A16k) ms=18432;; A30k) ms=30208;; esac
 for nd in $4; do for mode in $5; do for rep in $(seq 1 ${6:-2}); do
  if [ $mode = delta ]; then E="DFLASH_SAMPLE_DRAFT=0"; else E="DFLASH_SAMPLE_DRAFT=1 DFLASH_Q_TEMP=${mode#rs@}"; fi
  [ -n "$QDIR" ] && E="$E DFLASH_QDUMP=$QDIR/$tag.q"
  o=$(env $E DFLASH_SEED=$((rep*7919)) SPEC_TIMING=1 MUSE_WARMUP=1 MUSE_MAX_STEP_TOKENS=2048 PROMPT_FILE=$pf timeout 900 $R -backend native -backend_dir $BD -pte model/native-int4/model.ptn -tokenizer $T -native_device sycl:1 -max_session_tokens $ms -max_new_tokens ${NEW:-300} -temperature 1.0 -top_p 0.95 -top_k 64 -dflash -dflash_draft model/native-int4/dflash2.ptn -dflash_n_draft $nd -dflash_stats -prompt x 2>&1 >/dev/null | grep -E "^\[stats\]|speculative stats: session 1|native verify|spec phase")
  tps=$(echo "$o" | grep -oE "decode_tok_s=[0-9.]+" | cut -d= -f2); tok=$(echo "$o" | grep -oE "completion_tokens=[0-9]+" | cut -d= -f2)
  pa=$(echo "$o" | grep "session 1" | sed -E 's/.*proposed ([0-9]+) accepted ([0-9]+) verifies ([0-9]+);.*/\1 \2 \3/')
  fw=$(echo "$o" | grep -oE "issue\+sync\?\) [0-9.]+" | awk '{print $2}'); pr=$(echo "$o" | grep "spec phase" | sed -E 's/.*propose ([0-9.]+).*/\1/'); ac=$(echo "$o" | grep "spec phase" | sed -E 's/.*accept\+commit ([0-9.]+).*/\1/')
  echo "$tag $nd $mode $rep $tps $tok $pa $fw $pr $ac" >> $out; done; done; done; done
echo RS_DONE >> $out
