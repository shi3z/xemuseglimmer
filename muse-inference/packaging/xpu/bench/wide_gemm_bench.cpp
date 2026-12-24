// Micro-benchmark of ggml mul_mat on a quantized weight for 1..N activation columns, on the SYCL backend.
// Used to compare the fused dequant-GEMM (XMX/ESIMD) with the fp16-expansion + library GEMM path, the register
// file size of the tiles (env GGML_SYCL_XMX_GRF) and splitting N into several narrower launches.
//
// build: g++ -O2 -std=c++17 wide_gemm_bench.cpp -I<llama.cpp>/ggml/include -L<build>/ggml/src -lggml -lggml-base -Wl,-rpath,<build>/ggml/src
// usage: wide_gemm_bench <backend dir> <device name e.g. SYCL1> <type q4_K|q6_K> <K> <M> <chunk> <N1,N2,...> [reps]
//   chunk = columns per mul_mat node (0: one node for all N); the N columns run as ceil(N / chunk) nodes in one graph
// prints one JSON line per N: median ms, TFLOPS (2*K*M*N), weight GB/s (bytes of weights / time).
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

int main(int argc, char ** argv) {
    if (argc < 8) {
        fprintf(stderr, "usage: %s <backend dir> <device> <type> <K> <M> <chunk> <N,N,..> [reps]\n", argv[0]);
        return 1;
    }
    const std::string dir = argv[1], dev_name = argv[2], tname = argv[3];
    const int64_t     K = atol(argv[4]), M = atol(argv[5]);
    const int         chunk = atoi(argv[6]);
    const int         reps  = argc > 8 ? atoi(argv[8]) : 20;
    std::vector<int>  Ns;
    for (char * p = strtok(argv[7], ","); p; p = strtok(nullptr, ",")) {
        Ns.push_back(atoi(p));
    }
    const ggml_type type = tname == "q4_K" ? GGML_TYPE_Q4_K : tname == "q6_K" ? GGML_TYPE_Q6_K : GGML_TYPE_Q5_K;

    ggml_backend_load_all_from_path(dir.c_str());
    ggml_backend_dev_t dev = ggml_backend_dev_by_name(dev_name.c_str());
    if (!dev) {
        fprintf(stderr, "no device %s\n", dev_name.c_str());
        return 2;
    }
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);

    // weights: random floats quantized once on the host
    std::mt19937                          rng(1);
    std::normal_distribution<float>       nd(0.f, 0.05f);
    std::vector<float>                    wf((size_t) K * 256);
    const size_t                          row_bytes = ggml_row_size(type, K);
    std::vector<uint8_t>                  wq(row_bytes * M);
    for (int64_t r0 = 0; r0 < M; r0 += 256) {
        const int64_t rows = std::min<int64_t>(256, M - r0);
        for (size_t i = 0; i < (size_t) rows * K; ++i) wf[i] = nd(rng);
        ggml_quantize_chunk(type, wf.data(), wq.data() + r0 * row_bytes, 0, rows, K, nullptr);
    }
    const int maxN = *std::max_element(Ns.begin(), Ns.end());
    std::vector<float> xf((size_t) K * maxN);
    for (auto & v : xf) v = nd(rng) * 20.f;

    for (int N : Ns) {
        ggml_init_params ip = {ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true};
        ggml_context *   ctx = ggml_init(ip);
        ggml_tensor *    W   = ggml_new_tensor_2d(ctx, type, K, M);
        ggml_tensor *    X   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
        ggml_cgraph *    gf  = ggml_new_graph(ctx);
        const int        c   = chunk > 0 ? std::min(chunk, N) : N;
        std::vector<ggml_tensor *> outs;
        for (int c0 = 0; c0 < N; c0 += c) {
            const int      n  = std::min(c, N - c0);
            ggml_tensor *  xv = (n == N) ? X : ggml_view_2d(ctx, X, K, n, X->nb[1], (size_t) c0 * X->nb[1]);
            ggml_tensor *  o  = ggml_mul_mat(ctx, W, xv);
            ggml_build_forward_expand(gf, o);
            outs.push_back(o);
        }
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_backend_tensor_set(W, wq.data(), 0, wq.size());
        ggml_backend_tensor_set(X, xf.data(), 0, (size_t) K * N * sizeof(float));
        for (int w = 0; w < 3; ++w) ggml_backend_graph_compute(backend, gf);  // reorder + JIT + warm caches
        std::vector<double> t;
        for (int r = 0; r < reps; ++r) {
            auto a = std::chrono::steady_clock::now();
            ggml_backend_graph_compute(backend, gf);
            ggml_backend_synchronize(backend);
            t.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count());
        }
        std::sort(t.begin(), t.end());
        const double ms = t[t.size() / 2];
        const double flops = 2.0 * K * M * N;
        const char * grf = getenv("GGML_SYCL_XMX_GRF");
        const char * mc  = getenv("GGML_SYCL_XMX_MAX_COLS");
        printf("{\"type\":\"%s\",\"K\":%ld,\"M\":%ld,\"N\":%d,\"chunk\":%d,\"ms\":%.4f,\"min_ms\":%.4f,\"tflops\":%.3f,\"weight_GBs\":%.1f,"
               "\"grf\":\"%s\",\"max_cols\":\"%s\"}\n",
               tname.c_str(), (long) K, (long) M, N, chunk, ms, t[0], flops / ms / 1e9, (double) wq.size() / ms / 1e6,
               grf ? grf : "", mc ? mc : "");
        fflush(stdout);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    ggml_backend_free(backend);
    return 0;
}
