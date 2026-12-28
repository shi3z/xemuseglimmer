#!/bin/bash
# Layer-aware KV correctness: same prompts, flat layout vs windowed table (KV_WIN_SLOTS), greedy, LOGIT_DUMP, compare with w4a8_quality.py.
# usage: ring_quality.sh <work dir> <out dir> <chunk> <ntok> <sess> <prompt files...>   env ARMS="flat ring", RING_ENV="KV_WIN_SLOTS=4096", DFLASH=1 (adds -dflash greedy-draft)
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; export MKLROOT=/data/xe2work/mkl-devel/opt/intel/oneapi/mkl/2026.2
W=$1; O=$2; CH=$3; NT=$4; SS=$5; shift 5; cd $W; R=b7/examples/models/muse-glimmer-batching/muse_glimmer_batching_runner; BD=b7/executorch/backends/native/runtime/engine/ggml/ggml/backends; T=$HOME/xemuseglimmer/muse-inference/tokenizers/glimmer_1_5/tokenizer.json
FIRST=$1; shift; LIST=$(echo "$@" | tr ' ' ':'); X=""; [ -n "$DFLASH" ] && X="-dflash -dflash_draft model/native-int4/dflash2.ptn -dflash_n_draft 7"
for a in ${ARMS:-flat ring}; do
  LD="LOGIT_DUMP=$O/r_${TAG:-t}_$a.bin"; [ -n "$NODUMP" ] && LD="NOLD=1"
  E=""; [ $a = ring ] && E="${RING_ENV:-KV_WIN_SLOTS=4096}"
  env $E MUSE_LIST_PRINT=1 DFLASH_SAMPLE_DRAFT=0 PROMPT_FILE=$FIRST MUSE_WARMUP=0 MUSE_MAX_STEP_TOKENS=$CH $LD MUSE_PROMPT_LIST=$LIST $R -backend native -backend_dir $BD -pte model/native-int4/model.ptn -tokenizer $T -native_device sycl:1 -max_session_tokens $SS -max_new_tokens $NT -temperature 0 $X $EXTRA_ARGS -prompt x > $O/r_${TAG:-t}_$a.out 2> $O/r_${TAG:-t}_$a.err
  grep -E "^\[stats\]|^\[list|kv_layer_aware|speculative stats" $O/r_${TAG:-t}_$a.err | head -40 > $O/r_${TAG:-t}_$a.log
done
