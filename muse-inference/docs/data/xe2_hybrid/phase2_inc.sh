#!/bin/bash
# usage: inc.sh <tag> [env...] ; cached incremental prefill: context A then A + e new tokens (e = 16..1024), each hitting A's prompt-end checkpoint
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; export MKLROOT=/data/xe2work/mkl-devel/opt/intel/oneapi/mkl/2026.2
cd /data/xe2work; R=b7/examples/models/muse-glimmer-batching/muse_glimmer_batching_runner; BD=b7/executorch/backends/native/runtime/engine/ggml/ggml/backends; T=/home/shi3z/xemuseglimmer/muse-inference/tokenizers/glimmer_1_5/tokenizer.json
tag=$1; shift
for k in 8k 16k 32k 60k; do
  LIST=$(for e in 16 32 64 128 256 512 1024; do echo -n "r3/inc/B${k}_$e.txt:"; done | sed 's/:$//')
  case $k in 8k) ms=9984;; 16k) ms=18432;; 32k) ms=34304;; 60k) ms=62208;; esac
  env "$@" MUSE_WARMUP=1 MUSE_MAX_STEP_TOKENS=2048 MUSE_PROMPT_LIST=$LIST PROMPT_FILE=r3/inc/A$k.txt timeout 1500 $R -backend native -backend_dir $BD -pte model/native-int4/model.ptn -tokenizer $T -native_device sycl:1 -max_session_tokens $ms -max_sessions 4 -max_new_tokens 1 -temperature 0 -prefix_cache_entries 2 -prefix_checkpoint_prompt_end every -prefix_capture_slots 2 -prompt x 2>&1 >/dev/null | grep -E "^\[stats\]|^\[list" | sed -E "s/^/$tag $k /; s/completion_tokens.*//" >> r3/inc_$tag.txt
  echo "$tag $k done" >> r3/inc.log
done
echo INC_DONE_$tag >> r3/inc.log
