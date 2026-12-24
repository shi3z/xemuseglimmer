// Raw GEMM throughput on one GPU: oneMKL FP16 (f32 accumulate) vs INT8 (s8 x s8 -> s32), no dequantisation and no scaling.
// This is the upper bound for any W4A8 / integer-DPAS prefill path built on a library GEMM: it says whether integer GEMM is
// faster than FP16 at all, before the per-group scale handling of Q4_K (which a plain integer GEMM cannot do) is considered.
// usage: int8_vs_fp16_gemm <device index> <M> <K> <N1,N2,...> [reps]
#include <sycl/sycl.hpp>
#include <oneapi/mkl.hpp>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <vector>
namespace mkl = oneapi::mkl;
template <class F> static double time_ms(sycl::queue & q, int reps, F f) {
    for (int i = 0; i < 3; ++i) f();
    q.wait();
    std::vector<double> t;
    for (int i = 0; i < reps; ++i) {
        auto a = std::chrono::steady_clock::now(); f(); q.wait();
        t.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count());
    }
    std::sort(t.begin(), t.end()); return t[t.size() / 2];
}
int main(int argc, char ** argv) {
    if (argc < 5) { std::fprintf(stderr, "usage\n"); return 1; }
    const int dev = std::atoi(argv[1]); const int64_t M = std::atoll(argv[2]), K = std::atoll(argv[3]); const int reps = argc > 5 ? std::atoi(argv[5]) : 10;
    auto gpus = sycl::device::get_devices(sycl::info::device_type::gpu);
    sycl::queue q(gpus.at(dev), sycl::property::queue::in_order());
    std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    std::stringstream ss(argv[4]); std::string tok;
    while (std::getline(ss, tok, ',')) {
        const int64_t N = std::atoll(tok.c_str());
        // column-major C[M,N] = A[M,K] * B[K,N]  (A is the weight matrix)
        auto * Ah = sycl::malloc_device<sycl::half>(M * K, q); auto * Bh = sycl::malloc_device<sycl::half>(K * N, q); auto * Cf = sycl::malloc_device<float>(M * N, q);
        auto * Ai = sycl::malloc_device<int8_t>(M * K, q); auto * Bi = sycl::malloc_device<int8_t>(K * N, q); auto * Ci = sycl::malloc_device<int32_t>(M * N, q);
        auto * co = sycl::malloc_device<int32_t>(1, q);
        q.fill(Ah, sycl::half(0.01f), M * K); q.fill(Bh, sycl::half(0.01f), K * N); q.fill(Ai, int8_t(3), M * K); q.fill(Bi, int8_t(2), K * N); q.fill(co, 0, 1); q.wait();
        const double flop = 2.0 * M * K * N;
        double t16 = time_ms(q, reps, [&] {
            mkl::blas::column_major::gemm(q, mkl::transpose::nontrans, mkl::transpose::nontrans, M, N, K, 1.0f, Ah, M, Bh, K, 0.0f, Cf, M);
        });
        // the layout the engine uses for a ggml weight [K contiguous per row, M rows]: A^T * B, f16 in, f32 out
        double t16t = time_ms(q, reps, [&] {
            mkl::blas::column_major::gemm(q, mkl::transpose::trans, mkl::transpose::nontrans, M, N, K, 1.0f, Ah, K, Bh, K, 0.0f, Cf, M);
        });
        double t8t = time_ms(q, reps, [&] {
            mkl::blas::column_major::gemm(q, mkl::transpose::trans, mkl::transpose::nontrans, M, N, K, 1.0f, Ai, K, Bi, K, 0.0f, Ci, M);
        });
        std::printf("{\"layout\":\"A^T*B (engine)\",\"N\":%ld,\"fp16_ms\":%.3f,\"fp16_tflops\":%.1f,\"int8_ms\":%.3f,\"int8_tops\":%.1f}\n", (long) N, t16t, flop / t16t / 1e9, t8t, flop / t8t / 1e9);
        double t8 = time_ms(q, reps, [&] {
            mkl::blas::column_major::gemm(q, mkl::transpose::nontrans, mkl::transpose::nontrans, M, N, K, 1.0f, Ai, M, Bi, K, 0.0f, Ci, M);
        });
        std::printf("{\"layout\":\"A*B\",\"M\":%ld,\"K\":%ld,\"N\":%ld,\"fp16_ms\":%.3f,\"fp16_tflops\":%.1f,\"int8_ms\":%.3f,\"int8_tops\":%.1f,\"int8_over_fp16\":%.2f}\n", (long) M, (long) K, (long) N, t16, flop / t16 / 1e9, t8, flop / t8 / 1e9, t16 / t8);
        sycl::free(Ah, q); sycl::free(Bh, q); sycl::free(Cf, q); sycl::free(Ai, q); sycl::free(Bi, q); sycl::free(Ci, q); sycl::free(co, q);
    }
}
