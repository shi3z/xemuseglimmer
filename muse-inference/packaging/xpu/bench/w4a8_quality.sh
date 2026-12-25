#!/bin/bash
# Teacher-forced quality of the W4A8 path against the stock FP16/Q4_K path: both arms run the same prompts (resident process, MUSE_PROMPT_LIST,
# prefill chunk MUSE_MAX_STEP_TOKENS so that W4A8 is used in prefill), greedy, LOGIT_DUMP records the logits of the last prompt row and of every
# decoded row. usage: w4a8_quality.sh <work dir> <out dir> <chunk> <ntok> <prompt files...>   env W4A8_EXTRA passes more env (e.g. GGML_SYCL_W4A8_MIN_N=16)
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; export MKLROOT=/data/xe2work/mkl-devel/opt/intel/oneapi/mkl/2026.2
W=$1; O=$2; CH=$3; NT=$4; shift 4; cd $W; R=b7/examples/models/muse-glimmer-batching/muse_glimmer_batching_runner; BD=b7/executorch/backends/native/runtime/engine/ggml/ggml/backends; T=$HOME/xemuseglimmer/muse-inference/tokenizers/glimmer_1_5/tokenizer.json
FIRST=$1; shift; LIST=$(echo "$@" | tr ' ' ':')
for w in ${ARMS:-0 1}; do
  env GGML_SYCL_W4A8=$w $W4A8_EXTRA PROMPT_FILE=$FIRST MUSE_WARMUP=0 MUSE_MAX_STEP_TOKENS=$CH LOGIT_DUMP=$O/q_${TAG:-w}$w.bin MUSE_PROMPT_LIST=$LIST $R -backend native -backend_dir $BD -pte model/native-int4/model.ptn -tokenizer $T -native_device sycl:1 -max_session_tokens 4096 -max_new_tokens $NT -temperature 0 -prompt x 2>&1 >/dev/null | grep -E "^\[stats\]|^\[list" > $O/q_${TAG:-w}$w.log
done
