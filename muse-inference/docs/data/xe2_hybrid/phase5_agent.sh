#!/bin/bash
# usage: agent.sh <tag> <nd> <extra env...>  ; 10-turn agent session (growing prefix), official sampling, DFlash, wall time total
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; export MKLROOT=/data/xe2work/mkl-devel/opt/intel/oneapi/mkl/2026.2
cd /data/xe2work; R=b7/examples/models/muse-glimmer-batching/muse_glimmer_batching_runner; BD=b7/executorch/backends/native/runtime/engine/ggml/ggml/backends; T=/home/shi3z/xemuseglimmer/muse-inference/tokenizers/glimmer_1_5/tokenizer.json
tag=$1; nd=$2; shift 2
LIST=$(for i in 2 3 4 5 6 7 8 9 10; do echo -n "r3/agent/turn$i.txt:"; done | sed 's/:$//')
cache="-prefix_cache_entries 3 -prefix_checkpoint_prompt_end every -prefix_capture_slots 2"; [ "$tag" = nocache_* ] && cache=""
case $tag in nocache*) cache="";; esac
t0=$(date +%s.%N)
env "$@" SPEC_TIMING=1 MUSE_WARMUP=1 MUSE_MAX_STEP_TOKENS=2048 MUSE_PROMPT_LIST=$LIST PROMPT_FILE=r3/agent/turn1.txt timeout 3000 $R -backend native -backend_dir $BD -pte model/native-int4/model.ptn -tokenizer $T -native_device sycl:1 -max_session_tokens 24000 -max_sessions 4 -max_new_tokens 120 -temperature 1.0 -top_p 0.95 -top_k 64 -dflash -dflash_draft model/native-int4/dflash2.ptn -dflash_n_draft $nd $cache -prompt x 2>&1 >/dev/null | grep -E "^\[stats\]|^\[list" > r3/agent_$tag.txt
t1=$(date +%s.%N); echo "wall $(echo "$t1 - $t0" | bc)" >> r3/agent_$tag.txt; echo AGENT_DONE_$tag >> r3/agent.log
