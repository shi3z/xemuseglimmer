// Micro-benchmark of ggml_flash_attn_ext on the SYCL backend: query rows x KV length, GQA 16 (32 q heads, 2 kv heads, head dim 128, f16 KV).
// The dispatcher path is chosen by env (GGML_SYCL_MKL_FA_MIN_Q, GGML_SYCL_ENABLE_MKL_FA, GGML_SYCL_ENABLE_DNN), so one process = one variant.
// build: icpx -fsycl -O2 -std=c++17 attn_bench.cpp -I<ggml>/include -L<build>/ggml/src -lggml-base -Wl,-rpath,<same> -o attn_bench
// usage: attn_bench <backend dir> <device> <nq,nq,..> <nkv,nkv,..> [reps=30] [ops per graph=8]  -> one JSON line per (nq, nkv): median ms per attention op
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
static uint16_t f2h(float f) { ggml_fp16_t h = ggml_fp32_to_fp16(f); uint16_t u; memcpy(&u, &h, 2); return u; }
int main(int argc, char ** argv) {
    if (argc < 5) { fprintf(stderr, "usage\n"); return 1; }
    std::vector<int> NQ, NKV;
    for (char * p = strtok(argv[3], ","); p; p = strtok(nullptr, ",")) NQ.push_back(atoi(p));
    for (char * p = strtok(argv[4], ","); p; p = strtok(nullptr, ",")) NKV.push_back(atoi(p));
    const int reps = argc > 5 ? atoi(argv[5]) : 30, OPS = argc > 6 ? atoi(argv[6]) : 8;
    ggml_backend_load_all_from_path(argv[1]);
    ggml_backend_dev_t dev = ggml_backend_dev_by_name(argv[2]);
    if (!dev) { fprintf(stderr, "no device\n"); return 2; }
    ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
    const int D = 128, NH = 32, NKH = 2;
    std::mt19937 rng(1); std::normal_distribution<float> nd(0.f, 1.f);
    for (int nkv : NKV) for (int nq : NQ) {
        ggml_init_params ip = { 64 * 1024 * 1024, nullptr, true };
        ggml_context * c = ggml_init(ip);
        ggml_tensor * q = ggml_new_tensor_4d(c, GGML_TYPE_F32, D, nq, NH, 1);
        ggml_tensor * k = ggml_new_tensor_4d(c, GGML_TYPE_F16, D, nkv, NKH, 1);
        ggml_tensor * v = ggml_new_tensor_4d(c, GGML_TYPE_F16, D, nkv, NKH, 1);
        const int nqp = GGML_PAD(nq, 32);
        ggml_tensor * m = ggml_new_tensor_2d(c, GGML_TYPE_F16, nkv, nqp);
        ggml_cgraph * g = ggml_new_graph(c);
        ggml_tensor * prev = nullptr;
        for (int i = 0; i < OPS; ++i) {
            ggml_tensor * o = ggml_flash_attn_ext(c, q, k, v, m, 1.0f / sqrtf((float) D), 0.f, 0.f);
            ggml_build_forward_expand(g, o); prev = o;
        }
        (void) prev;
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, be);
        std::vector<float> qf((size_t) D * nq * NH); for (auto & x : qf) x = nd(rng);
        std::vector<uint16_t> kf((size_t) D * nkv * NKH), vf(kf.size()); for (auto & x : kf) x = f2h(nd(rng)); for (auto & x : vf) x = f2h(nd(rng));
        std::vector<uint16_t> mf((size_t) nkv * nqp);
        for (int r = 0; r < nqp; ++r) for (int j = 0; j < nkv; ++j) mf[(size_t) r * nkv + j] = (r < nq && j <= nkv - nq + r) ? 0 : 0xFC00;
        ggml_backend_tensor_set(q, qf.data(), 0, qf.size() * 4); ggml_backend_tensor_set(k, kf.data(), 0, kf.size() * 2);
        ggml_backend_tensor_set(v, vf.data(), 0, vf.size() * 2); ggml_backend_tensor_set(m, mf.data(), 0, mf.size() * 2);
        for (int w = 0; w < 3; ++w) ggml_backend_graph_compute(be, g);
        std::vector<double> t;
        for (int r = 0; r < reps; ++r) {
            auto t0 = std::chrono::steady_clock::now(); ggml_backend_graph_compute(be, g); ggml_backend_synchronize(be);
            t.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / OPS);
        }
        std::sort(t.begin(), t.end());
        printf("{\"nq\":%d,\"nkv\":%d,\"ms\":%.4f,\"min_ms\":%.4f}\n", nq, nkv, t[t.size() / 2], t[0]); fflush(stdout);
        ggml_backend_buffer_free(buf); ggml_free(c);
    }
    return 0;
}
