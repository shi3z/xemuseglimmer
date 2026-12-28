#!/bin/bash
# Build and run the randomised CellCache property test (flat vs layer-aware window table). usage: run.sh <executorch checkout>
set -e; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; E=$1
icpx -std=c++17 -O2 -I$(dirname $E) $E/extension/llm/cache/cell_cache.cpp $(dirname $0)/kv_random_test.cpp -o /tmp/kv_random_test
for sl in 80 120 200 400 1000; do for ch in 8 16 40; do for sd in 1 2 3 4 5 6; do /tmp/kv_random_test $sl $ch $sd 3000; done; done; done
