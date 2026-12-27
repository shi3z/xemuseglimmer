#!/bin/bash
# Round 10 Phase 5: does OOM recovery preserve the SAMPLING distribution/state? Official sampling (T=1.0, top-p 0.95, top-k 64) with a fixed seed, 4 prompts x 48 tokens,
# flat K/V; KV_FAULT_GROW=n refuses the first n K/V growths (the ladder frees compute buffers and retries). Sampling is position-seeded, so a recovery that keeps tokens, KV and sampler state
# must give byte-identical text for the same seed; the DFlash arm (probabilistic draft, DFLASH_SEED) must match its own fault-free run.
# usage: fi_sampling.sh <work> <outdir>
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; export MKLROOT=/data/xe2work/mkl-devel/opt/intel/oneapi/mkl/2026.2
W=$1; O=$2; mkdir -p $O; cd $W; R=b7/examples/models/muse-glimmer-batching/muse_glimmer_batching_runner; BD=b7/executorch/backends/native/runtime/engine/ggml/ggml/backends; T=$HOME/xemuseglimmer/muse-inference/tokenizers/glimmer_1_5/tokenizer.json
L="r3/inc/A4k.txt:r3/inc/A8k.txt:r3/inc/A16k.txt:r3/inc/A32k.txt"
run() { tag=$1; shift
  env "$@" MUSE_LIST_PRINT=1 PROMPT_FILE=r3/inc/A4k.txt MUSE_WARMUP=0 MUSE_MAX_STEP_TOKENS=512 MUSE_PROMPT_LIST=$L $R -backend native -backend_dir $BD -pte model/native-int4/model.ptn -tokenizer $T -native_device sycl:1 -max_session_tokens 40000 -max_new_tokens 48 -temperature 1.0 -top_p 0.95 -top_k 64 $XA -prompt x > $O/$tag.out 2> $O/$tag.err
  echo "$tag $(md5sum < $O/$tag.out | cut -c1-12) ladder_events=$(grep -c 'oom_ladder.*released' $O/$tag.err)"; }
# (the plain sampler has no seed flag in the runner, so only the seeded DFlash path - DFLASH_SEED - can be compared byte for byte)
XA="-dflash -dflash_draft model/native-int4/dflash2.ptn -dflash_n_draft 7"; run sd_fi0 DFLASH_SAMPLE_DRAFT=1 DFLASH_SEED=5; run sd_fi0b DFLASH_SAMPLE_DRAFT=1 DFLASH_SEED=5; run sd_fi3 DFLASH_SAMPLE_DRAFT=1 DFLASH_SEED=5 KV_FAULT_GROW=3; run sd_fi4 DFLASH_SAMPLE_DRAFT=1 DFLASH_SEED=5 KV_FAULT_GROW=4; run sd_seed6 DFLASH_SAMPLE_DRAFT=1 DFLASH_SEED=6
