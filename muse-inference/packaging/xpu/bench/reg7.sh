#!/bin/bash
# Round 10 Phase 7 regression. usage: reg7.sh <work> <outdir> <label>
# BASELINE arm = main behaviour of the same binary (flat K/V, no injected fault, prefix cache 0). CANDIDATE arms switch one feature each:
#  T1 rewind guard / layer-aware KV: KV_WIN_SLOTS=4096 ring vs flat, greedy, plain and DFlash (DFlash exercises rollback = rewind)
#  T2 compute-buffer release rung: KV_FAULT_GROW=2,4 (ladder runs) vs fault-free, greedy plain and DFlash
#  T3 prefix_cache_entries 8 vs 0 (pfx_regress.py)
# PASS = generated text identical to the baseline. Each arm's raw stderr is kept.
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; export MKLROOT=/data/xe2work/mkl-devel/opt/intel/oneapi/mkl/2026.2
W=$1; O=$2; L=$3; mkdir -p $O; B=$HOME/xemuseglimmer/muse-inference/packaging/xpu/bench; cd $W
RQ=$B/ring_quality.sh; FILES="r3/inc/A4k.txt r3/inc/A8k.txt r3/inc/A16k.txt r3/inc/A32k.txt"
txt() { grep -a "^\[listtext" $1 | md5sum | cut -c1-12; }
n() { grep -a -c "^\[listtext" $1; }
NODUMP=1 ARMS="flat ring" TAG=${L}_t1p $RQ $W $O 512 48 40000 $FILES > $O/${L}_t1p.log 2>&1
DFLASH=1 NODUMP=1 ARMS="flat ring" TAG=${L}_t1d $RQ $W $O 512 48 40000 $FILES > $O/${L}_t1d.log 2>&1
NODUMP=1 ARMS=flat TAG=${L}_t2p0 $RQ $W $O 512 48 40000 $FILES > /dev/null 2>&1
KV_FAULT_GROW=2 NODUMP=1 ARMS=flat TAG=${L}_t2p2 $RQ $W $O 512 48 40000 $FILES > /dev/null 2>&1
KV_FAULT_GROW=4 NODUMP=1 ARMS=flat TAG=${L}_t2p4 $RQ $W $O 512 48 40000 $FILES > /dev/null 2>&1
DFLASH=1 NODUMP=1 ARMS=flat TAG=${L}_t2d0 $RQ $W $O 512 48 40000 $FILES > /dev/null 2>&1
DFLASH=1 KV_FAULT_GROW=3 NODUMP=1 ARMS=flat TAG=${L}_t2d3 $RQ $W $O 512 48 40000 $FILES > /dev/null 2>&1
python3 $B/pfx_regress.py $W $O/${L}_t3.json > $O/${L}_t3.log 2>&1
r() { echo "$1 $(txt $O/r_${L}_$2.err) turns=$(n $O/r_${L}_$2.err) ladder=$(grep -a -c 'oom_ladder.*released' $O/r_${L}_$2.err)"; }
{ r "T1p-flat(baseline)" t1p_flat; r "T1p-ring(candidate)" t1p_ring; r "T1d-flat(baseline)" t1d_flat; r "T1d-ring(candidate)" t1d_ring
  r "T2p-nofault(baseline)" t2p0_flat; r "T2p-fault2" t2p2_flat; r "T2p-fault4" t2p4_flat; r "T2d-nofault(baseline)" t2d0_flat; r "T2d-fault3" t2d3_flat
  echo "T3 $(cat $O/${L}_t3.log | tail -1)"; } > $O/${L}_summary.txt; cat $O/${L}_summary.txt
