#!/bin/bash
cd /data/xe2work
r3/agent.sh nocache_stock_nd15 15 GGML_SYCL_MKL_FA_MIN_Q=32
r3/agent.sh cache_stock_nd15 15 GGML_SYCL_MKL_FA_MIN_Q=32
r3/agent.sh cache_tuned_nd7 7 GGML_SYCL_MKL_FA_MIN_Q=12
r3/agent.sh cache_tuned_adaptive 15 GGML_SYCL_MKL_FA_MIN_Q=12 DFLASH_ADAPTIVE=1
