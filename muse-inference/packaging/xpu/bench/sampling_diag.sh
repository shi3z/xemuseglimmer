#!/bin/bash
# DFlash acceptance under greedy vs official sampling (T=1, top_p=0.95, top_k=64), per prompt class and context.
# usage: sampling_diag.sh <work dir> <out.txt> <n_draft> <prompt:maxsess ...>  ; lines: "TAG mode key=value..." plus raw diag lines
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; export MKLROOT=/data/xe2work/mkl-devel/opt/intel/oneapi/mkl/2026.2
W=$1; out=$2; nd=$3; shift 3; cd $W; R=b7/examples/models/muse-glimmer-batching/muse_glimmer_batching_runner; BD=b7/executorch/backends/native/runtime/engine/ggml/ggml/backends; T=$HOME/xemuseglimmer/muse-inference/tokenizers/glimmer_1_5/tokenizer.json
for item in "$@"; do pf=${item%%:*}; ms=${item##*:}; tag=$(basename $pf .txt)
 for mode in greedy sampled; do
  if [ $mode = sampled ]; then S="-temperature 1.0 -top_p 0.95 -top_k 64"; D=1; else S="-temperature 0"; D=""; fi
  echo "### $tag $mode nd=$nd" >> $out
  SAMPLE_DIAG=$D SPEC_TIMING=1 MUSE_WARMUP=1 MUSE_MAX_STEP_TOKENS=2048 PROMPT_FILE=$pf timeout 900 $R -backend native -backend_dir $BD -pte model/native-int4/model.ptn -tokenizer $T -native_device sycl:1 -max_session_tokens $ms -max_new_tokens 300 $S -dflash -dflash_draft model/native-int4/dflash2.ptn -dflash_n_draft $nd -dflash_stats -prompt x 2>&1 >/dev/null | grep -E "^\[stats\]|sample_diag|speculative stats|spec accept hist|spec phase|verify ms/verify" | cut -c1-900 >> $out
 done; done
echo DIAG_DONE >> $out
