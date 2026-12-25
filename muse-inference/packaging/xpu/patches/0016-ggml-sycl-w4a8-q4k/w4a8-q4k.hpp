#pragma once
// Opt-in W4A8 integer-DPAS matmul for Q4_K weights that are Meta's QAT g256 integers (every super-block has all eight sub-scales == 1
// and equal sub-mins). Reads the reordered (planar) Q4_K weights IN PLACE: no second weight copy, no re-quantisation of the weights.
// The activations are quantised to int8 per 256 values (the only lossy step). GGML_SYCL_W4A8=1 enables it for N in
// [GGML_SYCL_W4A8_MIN_N (48), GGML_SYCL_W4A8_MAX_N (384)] columns. Design notes and measurements: docs/bline_port/.
#include "common.hpp"

// Called once after a Q4_K tensor has been reordered: scans every super-block and records whether the tensor is eligible.
void ggml_sycl_w4a8_register_q4k(const void * data_device, int64_t nblocks, dpct::queue_ptr stream);
// Runs dst = src0 * src1 and returns true when the W4A8 path applies to this call, false when the caller must use the normal path.
bool ggml_sycl_w4a8_q4k_try(ggml_backend_sycl_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
// Debug (GGML_SYCL_W4A8_CHECK=1): compares the side-buffer W4A8 result of the call just made with dst of the normal path and logs it.
void ggml_sycl_w4a8_check_compare(dpct::queue_ptr q, const ggml_tensor * dst);
