// W4A8 integer-DPAS GEMM for RE-QUANTISED weights (branch experimental-w4a8-requant).
// 4 bit unsigned weights u (0..15) with a scale s and zero point z per row (per-row) or per group of 32*FG values (group-wise):
//     w ~= s * (u - z)
// and dynamically quantised int8 activations (per 256-block or per token scale dy):
//     out[n][m] = sum_groups s[m][g] * dy[n] * ( sum_{k in g} u[m][k]*y[n][k]  -  z[m][g] * sum_{k in g} y[n][k] )
// One s8 DPAS per 32 K values (u is 0..15, exact as int8), int32 accumulation, correction only at the end of a group.
//   mode 0: group-wise weights, flush every FG sub-blocks (G = 32*FG)
//   mode 1: per-row weights, activation scale per 256-block, flush once per 256-block, s applied at the end
//   mode 2: per-row weights, per-token activation scale: no flush inside K at all, one epilogue (the "simple" path)
// The weights are read from a repacked file written by w4a8_requant.py (DPAS B-operand order, nibbles), activations from fp32.
//
// build: icpx -fsycl -O2 -std=c++17 w4a8_requant_bench.cpp -o w4a8_requant_bench
// usage: w4a8_requant_bench <gpu> <weights prefix> <x.f32> <K> <M> <Nx> <N> <mode> <FG> <NB> <act: block|token> <reps> <out.f32>
//   N columns are timed (activations of the first Nx columns are repeated if N > Nx); out.f32 receives the first Nx columns
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

static std::vector<char> slurp(const std::string & p) {
    FILE * f = fopen(p.c_str(), "rb"); if (!f) { fprintf(stderr, "cannot open %s\n", p.c_str()); exit(2); }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET); std::vector<char> v(n); if (fread(v.data(), 1, n, f) != (size_t) n) exit(3); fclose(f); return v;
}

// ---- activation quantisation: 3 small kernels (block amax, quantise + sub-block sums, per-column total sum)
static void quant_act(sycl::queue & q, const float * x, float * amaxb, int8_t * yq, int * ysum, float * dy, int * ytot, int N, int K, bool token) {
    const int bpr = K / 256;
    q.parallel_for(sycl::range<1>((size_t) N * bpr), [=](sycl::id<1> id) {
        const float * p = x + (size_t) (id[0] / bpr) * K + (size_t) (id[0] % bpr) * 256; float a = 0.f;
        for (int i = 0; i < 256; ++i) a = sycl::fmax(a, sycl::fabs(p[i]));
        amaxb[id[0]] = a;
    });
    q.parallel_for(sycl::range<1>((size_t) N * bpr), [=](sycl::id<1> id) {
        const int n = (int) (id[0] / bpr), b = (int) (id[0] % bpr), cb = n / 8, m = n % 8;
        float a = amaxb[id[0]]; if (token) { a = 0.f; for (int i = 0; i < bpr; ++i) a = sycl::fmax(a, amaxb[(size_t) n * bpr + i]); }
        const float is = a > 0.f ? 127.f / a : 0.f; const float * p = x + (size_t) n * K + (size_t) b * 256;
        dy[((size_t) cb * bpr + b) * 8 + m] = a / 127.f;
        for (int j = 0; j < 8; ++j) {
            int bs = 0; int8_t * o = yq + ((((size_t) cb * bpr + b) * 8 + j) * 8 + m) * 32;
            for (int l = 0; l < 32; ++l) { int v = sycl::clamp((int) sycl::rint(p[32 * j + l] * is), -127, 127); o[l] = (int8_t) v; bs += v; }
            ysum[(((size_t) cb * bpr + b) * 8 + j) * 8 + m] = bs;
        }
    });
    q.parallel_for(sycl::range<1>((size_t) N), [=](sycl::id<1> id) {
        const int n = (int) id[0], cb = n / 8, m = n % 8; int t = 0;
        for (int b = 0; b < bpr; ++b) for (int j = 0; j < 8; ++j) t += ysum[(((size_t) cb * bpr + b) * 8 + j) * 8 + m];
        ytot[n] = t;
    }).wait();
}

template <int MODE, int FG, int NB, int TR>
static sycl::event gemm(sycl::queue & q, const uint8_t * W, const float * S, const uint8_t * Z, const int8_t * yq, const int * ysum, const int * ytot, const float * dy,
                        float * out, int M, int N, int bpr) {
    const int ntiles = M / 16 / TR, ncg = (N + 8 * NB - 1) / (8 * NB), ng = MODE == 0 ? bpr * (8 / FG) : 1;
    return q.parallel_for(sycl::range<1>((size_t) ntiles * ncg),
        sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
        [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            const int t0 = (int) (id[0] / ncg) * TR, cg = (int) (id[0] % ncg), cb0 = cg * NB;
            constexpr int NA = TR * NB * 128;   // accumulator element (tr, cb): offset (tr * NB + cb) * 128
            simd<float, NA> oacc = 0.f;
            simd<int, NA>   acc  = 0;
            for (int blk = 0; blk < bpr; ++blk) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    simd<uint32_t, 128> x[TR];
#pragma unroll
                    for (int tr = 0; tr < TR; ++tr) x[tr] = block_load<uint32_t, 128>((const uint32_t *) (W + ((size_t) (t0 + tr) * bpr + blk) * 2048 + c * 512));
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int j = 2 * c + h;
                        simd<int8_t, 512> B[TR];
#pragma unroll
                        for (int tr = 0; tr < TR; ++tr) { simd<uint32_t, 128> qv = h == 0 ? (x[tr] & 0x0F0F0F0Fu) : ((x[tr] >> 4) & 0x0F0F0F0Fu); B[tr] = qv.template bit_cast_view<int8_t>(); }
#pragma unroll
                        for (int cb = 0; cb < NB; ++cb) {
                            simd<int8_t, 256> A = block_load<int8_t, 256>(yq + ((((size_t) (cb0 + cb) * bpr + blk) * 8 + j) * 256));
#pragma unroll
                            for (int tr = 0; tr < TR; ++tr) {
                                auto a = acc.template select<128, 1>((tr * NB + cb) * 128);
                                a = xmx::dpas<8, 8, int>(simd<int, 128>(a), B[tr], A);
                            }
                        }
                        if constexpr (MODE == 0) {
                            if ((j + 1) % FG == 0) {
                                const int g = blk * (8 / FG) + j / FG;
#pragma unroll
                                for (int tr = 0; tr < TR; ++tr) {
                                    simd<float, 128> sr = block_load<float, 16>(S + ((size_t) (t0 + tr) * ng + g) * 16).template replicate<8>();
                                    simd<int, 128>   zr = convert<int>(block_load<uint8_t, 16>(Z + ((size_t) (t0 + tr) * ng + g) * 16)).template replicate<8>();
#pragma unroll
                                    for (int cb = 0; cb < NB; ++cb) {
                                        const size_t ib = (size_t) (cb0 + cb) * bpr + blk;
                                        simd<int, 8> ys = 0;
                                        for (int jj = j + 1 - FG; jj <= j; ++jj) ys += block_load<int, 8>(ysum + (ib * 8 + jj) * 8);
                                        simd<float, 8>   d8 = block_load<float, 8>(dy + ib * 8);
                                        simd<int, 128>   ysr = ys.template replicate_vs_w_hs<8, 1, 16, 0>(0);
                                        simd<float, 128> dyv = d8.template replicate_vs_w_hs<8, 1, 16, 0>(0);
                                        const int        o = (tr * NB + cb) * 128;
                                        oacc.template select<128, 1>(o) += dyv * sr * convert<float>(acc.template select<128, 1>(o) - zr * ysr);
                                    }
                                }
                                acc = 0;
                            }
                        }
                    }
                }
                if constexpr (MODE == 1) {
#pragma unroll
                    for (int tr = 0; tr < TR; ++tr) {
                        simd<int, 128> zr = convert<int>(block_load<uint8_t, 16>(Z + (size_t) (t0 + tr) * 16)).template replicate<8>();
#pragma unroll
                        for (int cb = 0; cb < NB; ++cb) {
                            const size_t ib = (size_t) (cb0 + cb) * bpr + blk;
                            simd<int, 8> ys = 0;
                            for (int jj = 0; jj < 8; ++jj) ys += block_load<int, 8>(ysum + (ib * 8 + jj) * 8);
                            simd<float, 8>   d8 = block_load<float, 8>(dy + ib * 8);
                            simd<int, 128>   ysr = ys.template replicate_vs_w_hs<8, 1, 16, 0>(0);
                            simd<float, 128> dyv = d8.template replicate_vs_w_hs<8, 1, 16, 0>(0);
                            const int        o = (tr * NB + cb) * 128;
                            oacc.template select<128, 1>(o) += dyv * convert<float>(acc.template select<128, 1>(o) - zr * ysr);
                        }
                    }
                    acc = 0;
                }
            }
            if constexpr (MODE != 0) {
#pragma unroll
                for (int tr = 0; tr < TR; ++tr) {
                    simd<float, 128> sr = block_load<float, 16>(S + (size_t) (t0 + tr) * 16).template replicate<8>();
                    simd<int, 128>   zr = convert<int>(block_load<uint8_t, 16>(Z + (size_t) (t0 + tr) * 16)).template replicate<8>();
#pragma unroll
                    for (int cb = 0; cb < NB; ++cb) {
                        const int o = (tr * NB + cb) * 128;
                        if constexpr (MODE == 1) {
                            oacc.template select<128, 1>(o) *= sr;
                        } else {
                            simd<int, 8> yt = 0; simd<float, 8> d8 = block_load<float, 8>(dy + ((size_t) (cb0 + cb) * bpr) * 8);
                            for (int m = 0; m < 8; ++m) yt[m] = ((cb0 + cb) * 8 + m) < N ? ytot[(cb0 + cb) * 8 + m] : 0;
                            simd<int, 128>   ysr = yt.template replicate_vs_w_hs<8, 1, 16, 0>(0);
                            simd<float, 128> dyv = d8.template replicate_vs_w_hs<8, 1, 16, 0>(0);
                            oacc.template select<128, 1>(o) = dyv * sr * convert<float>(acc.template select<128, 1>(o) - zr * ysr);
                        }
                    }
                }
            }
#pragma unroll
            for (int tr = 0; tr < TR; ++tr)
#pragma unroll
                for (int cb = 0; cb < NB; ++cb)
#pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        const int col = (cb0 + cb) * 8 + m;
                        if (col < N) block_store<float, 16>(out + (size_t) col * M + (t0 + tr) * 16, oacc.template select<16, 1>((tr * NB + cb) * 128 + m * 16));
                    }
        });
}

int main(int argc, char ** argv) {
    if (argc < 14) { fprintf(stderr, "usage: see header\n"); return 1; }
    const int gpu = atoi(argv[1]); const std::string pre = argv[2]; const int K = atoi(argv[4]), M = atoi(argv[5]), Nx = atoi(argv[6]), N = atoi(argv[7]), mode = atoi(argv[8]), FG = atoi(argv[9]), NBv = atoi(argv[10]);
    const int TRv = getenv("W4A8_TR") ? atoi(getenv("W4A8_TR")) : 1; const bool token = std::string(argv[11]) == "token"; const int reps = atoi(argv[12]); const int bpr = K / 256;
    sycl::queue q(sycl::device::get_devices(sycl::info::device_type::gpu).at(gpu), sycl::property::queue::in_order());
    auto w = slurp(pre + ".w4"), s = slurp(pre + ".s"), z = slurp(pre + ".z"), xr = slurp(argv[3]);
    std::vector<float> xf((size_t) N * K); for (int n = 0; n < N; ++n) memcpy(&xf[(size_t) n * K], &xr[(size_t) (n % Nx) * K * 4], (size_t) K * 4);
    const int CHreq = getenv("W4A8_COLS_PER_LAUNCH") ? atoi(getenv("W4A8_COLS_PER_LAUNCH")) : 512; const int CH = std::max(8 * NBv, CHreq / (8 * NBv) * (8 * NBv));  // launch width: a multiple of the column group
    const int NP = (N + CH - 1) / CH * CH;
    auto * dW = sycl::malloc_device<uint8_t>(w.size(), q); q.memcpy(dW, w.data(), w.size()); auto * dS = sycl::malloc_device<float>(s.size() / 4, q); q.memcpy(dS, s.data(), s.size());
    auto * dZ = sycl::malloc_device<uint8_t>(z.size(), q); q.memcpy(dZ, z.data(), z.size());
    auto * dX = sycl::malloc_device<float>((size_t) NP * K, q); q.memset(dX, 0, (size_t) NP * K * 4); q.memcpy(dX, xf.data(), xf.size() * 4);
    auto * dA = sycl::malloc_device<float>((size_t) NP * bpr, q); auto * dYq = sycl::malloc_device<int8_t>((size_t) NP / 8 * bpr * 8 * 256, q);
    auto * dYs = sycl::malloc_device<int>((size_t) NP / 8 * bpr * 8 * 8, q); auto * dDy = sycl::malloc_device<float>((size_t) NP / 8 * bpr * 8, q);
    auto * dYt = sycl::malloc_device<int>(NP, q); auto * dO = sycl::malloc_device<float>((size_t) NP * M, q);
    q.memset(dYq, 0, (size_t) NP / 8 * bpr * 8 * 256); q.memset(dYs, 0, (size_t) NP / 8 * bpr * 64 * 4); q.memset(dDy, 0, (size_t) NP / 8 * bpr * 8 * 4); q.memset(dYt, 0, NP * 4).wait();
    auto run_gemm = [&] {
        for (int c0 = 0; c0 < N; c0 += CH) {
            const int nn = std::min(CH, N - c0), cbo = c0 / 8;
            const int8_t * yq_ = dYq + (size_t) cbo * bpr * 8 * 256; const int * ys_ = dYs + (size_t) cbo * bpr * 64; const int * yt_ = dYt + c0; const float * dy_ = dDy + (size_t) cbo * bpr * 8; float * o_ = dO + (size_t) c0 * M;
#define CASE(MD, F, NBX, TRX) if (mode == MD && FG == F && NBv == NBX && TRv == TRX) gemm<MD, F, NBX, TRX>(q, dW, dS, dZ, yq_, ys_, yt_, dy_, o_, M, nn, bpr).wait(); else
#define ROW(NBX, TRX) CASE(1, 8, NBX, TRX) CASE(2, 8, NBX, TRX)
#define GRP(NBX, TRX) CASE(0, 1, NBX, TRX) CASE(0, 2, NBX, TRX) CASE(0, 4, NBX, TRX) CASE(0, 8, NBX, TRX)
            ROW(4, 1) ROW(2, 2) ROW(3, 2) ROW(4, 2) ROW(2, 3) ROW(3, 3) ROW(2, 4) ROW(3, 4) GRP(4, 1) GRP(3, 2) GRP(2, 4) GRP(3, 3) GRP(3, 4)
            { fprintf(stderr, "unsupported mode/FG/NB/TR\n"); exit(4); }
#undef ROW
#undef GRP
#undef CASE
        }
    };
    auto run_q = [&] { quant_act(q, dX, dA, dYq, dYs, dDy, dYt, N, K, token); };
    auto med = [&](auto f) { f(); f(); std::vector<double> t; for (int i = 0; i < reps; ++i) { auto a = std::chrono::steady_clock::now(); f(); t.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count()); } std::sort(t.begin(), t.end()); return t[t.size() / 2]; };
    if (getenv("W4A8_TRACE")) { fprintf(stderr, "alloc ok\n"); run_q(); fprintf(stderr, "quant ok\n"); run_gemm(); fprintf(stderr, "gemm ok\n"); }
    const double tq = med(run_q); run_q(); const double tg = med(run_gemm); const double tt = med([&] { run_q(); run_gemm(); });
    const int No = std::min(N, Nx); std::vector<float> o((size_t) No * M); q.memcpy(o.data(), dO, o.size() * 4).wait();
    FILE * f = fopen(argv[13], "wb"); fwrite(o.data(), 4, o.size(), f); fclose(f);
    const double fl = 2.0 * M * (double) K * N;
    printf("{\"mode\":%d,\"FG\":%d,\"NB\":%d,\"act\":\"%s\",\"K\":%d,\"M\":%d,\"N\":%d,\"quant_ms\":%.3f,\"gemm_ms\":%.3f,\"total_ms\":%.3f,\"total_tflops_eff\":%.1f,\"gemm_tflops_eff\":%.1f}\n",
           mode, FG, NBv, token ? "token" : "block", K, M, N, tq, tg, tt, fl / tt / 1e9, fl / tg / 1e9);
}
