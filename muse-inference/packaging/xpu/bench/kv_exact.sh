#!/bin/bash
# Phase 2 KV correctness: flat KV (reference) vs layer-aware KV on identical, forced prompts (the agent chain: base, then every turn of 2 episodes =
# prefix-cache restore / fork / checkpoint eviction), greedy, 4 tokens each, LOGIT_DUMP of every row, compared with w4a8_quality.py.
# usage: kv_exact.sh <work dir> <slots> <tag> [DFLASH=1 for greedy speculative rows]
W=$1; SLOTS=$2; TAG=$3; B=$(dirname $0); D=$W/r3/agentb/fixslots4096_60k; O=$W/r3/kvx; mkdir -p $O
FILES=$(ls $D/e0_t?.txt $D/e1_t?.txt | tr '\n' ' ')
EXTRA_ARGS="-prefix_cache_entries 4 -prefix_checkpoint_prompt_end every -prefix_capture_slots 2" ARMS="flat ring" RING_ENV="KV_WIN_SLOTS=$SLOTS" TAG=$TAG $B/ring_quality.sh $W $O 512 4 66000 $D/base.txt $FILES
/data/xe2work/venv/bin/python -I $B/../w4a8_quality.py $O/r_${TAG}_flat.bin $O/r_${TAG}_ring.bin $O/q_${TAG}.json
