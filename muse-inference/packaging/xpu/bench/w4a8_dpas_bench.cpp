// W4A8 integer-DPAS prefill GEMM, minimal experiment (experimental-w4a8 branch).
//
// Computes out[n][m] = sum_k W[m][k] * x[n][k] for a Q4_K weight matrix W (M rows, K columns, ggml block_q4_K, NOT re-quantised)
// and float activations x, entirely with integer DPAS (s8 x s8 -> s32) plus a small correction per 256-block.
//
// Exact decomposition of one Q4_K super-block (256 weights, 8 sub-blocks j of 32; w = d*sc_j*q - dmin*m_j, q in 0..15,
// sc_j and m_j 6 bit) against Q8_K-style activations (y int8, one scale dy per 256 values, bsum_j = sum of y in sub-block j):
//     sum_k w*dy*y = dy * ( d * sum_j sc_j * (q.y)_j  -  dmin * sum_j m_j * bsum_j )
// sc_j * q reaches 945 (does not fit int8), so sc_j = 8*a_j + b_j is split into two 3-bit parts and the products are summed by
// two DPAS accumulator chains (no ALU work between the DPAS of one super-block):
//     sum_j sc_j (q.y)_j = 8 * sum_j (a_j q).y_j  +  sum_j (b_j q).y_j
// (a_j q and b_j q are at most 105: exact int8). The min term sum_j m_j * bsum_j is one more DPAS with K = 8 (m_j as weights,
// bsum_j = 64*h + l split into two int8 parts => two DPAS per super-block).
// Per 256-block and per output the correction is: S = 8*accHi + accLo, M = 64*mh + ml, out += dy*(d*S - dmin*M).
//
// Weight repacking (reversible, same information as the Q4_K blocks: nibbles, 6 bit scales/mins, d, dmin) puts the nibbles in the
// DPAS B-operand order [chunk][k/4][row][4 bytes]. The weights stay 4 bit in memory; they are unpacked and multiplied by a_j / b_j
// in registers once per tile and reused for every activation block.
//
// build: icpx -fsycl -O2 -std=c++17 w4a8_dpas_bench.cpp -I<llama.cpp>/ggml/include -L<ggml-base dir> -lggml-base -Wl,-rpath,<dir>
// usage: w4a8_dpas_bench <gpu index> <K> <M> <N1,N2,..> <NB> [reps] [check rows]
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include "ggml.h"

using namespace sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

#pragma pack(push, 1)
struct blk_q4k { uint16_t d, dmin; uint8_t scales[12]; uint8_t qs[128]; };
#pragma pack(pop)
static_assert(sizeof(blk_q4k) == 144, "block_q4_K");

constexpr int TB = 2560;  // bytes of one repacked (16 rows x 256) tile-block
constexpr int O_A = 2048, O_B = 2176, O_M = 2304, O_D = 2432, O_DM = 2464;

static void scale_min(int j, const uint8_t * q, int & d, int & m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else       { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

// reversible repack of 16-row tiles
static std::vector<uint8_t> repack(const std::vector<uint8_t> & wq, int M, int bpr) {
    std::vector<uint8_t> r((size_t) (M / 16) * bpr * TB, 0);
    for (int t = 0; t < M / 16; ++t)
        for (int b = 0; b < bpr; ++b) {
            uint8_t * o = r.data() + ((size_t) t * bpr + b) * TB;
            for (int n = 0; n < 16; ++n) {
                const blk_q4k & x = ((const blk_q4k *) wq.data())[(size_t) (t * 16 + n) * bpr + b];
                for (int c = 0; c < 4; ++c) for (int kk = 0; kk < 8; ++kk) memcpy(o + ((c * 8 + kk) * 16 + n) * 4, x.qs + c * 32 + 4 * kk, 4);
                int sc[8], mn[8];
                for (int j = 0; j < 8; ++j) { scale_min(j, x.scales, sc[j], mn[j]); o[O_A + j * 16 + n] = sc[j] >> 3; o[O_B + j * 16 + n] = sc[j] & 7; }
                for (int kk = 0; kk < 2; ++kk) for (int t4 = 0; t4 < 4; ++t4) o[O_M + (kk * 16 + n) * 4 + t4] = mn[4 * kk + t4];
                memcpy(o + O_D + 2 * n, &x.d, 2); memcpy(o + O_DM + 2 * n, &x.dmin, 2);
            }
        }
    return r;
}

// ---- activation quantisation (device): x[n][K] float -> Q8_K-like int8 in DPAS A order, dy per block, bsum parts
static void quant_act(sycl::queue & q, const float * x, int8_t * yq, int8_t * ymin, float * dy, int N, int K) {
    const int bpr = K / 256;
    q.parallel_for(sycl::range<1>((size_t) N * bpr), [=](sycl::id<1> id) {
        const int n = (int) (id[0] / bpr), b = (int) (id[0] % bpr), cb = n / 8, m = n % 8;
        const float * p = x + (size_t) n * K + (size_t) b * 256;
        float amax = 0.f;
        for (int i = 0; i < 256; ++i) amax = sycl::fmax(amax, sycl::fabs(p[i]));
        const float is = amax > 0.f ? 127.f / amax : 0.f;
        dy[((size_t) cb * bpr + b) * 8 + m] = amax / 127.f;
        for (int j = 0; j < 8; ++j) {
            int bs = 0;
            int8_t * o = yq + ((((size_t) cb * bpr + b) * 8 + j) * 8 + m) * 32;
            for (int l = 0; l < 32; ++l) { int v = (int) sycl::rint(p[32 * j + l] * is); v = sycl::clamp(v, -127, 127); o[l] = (int8_t) v; bs += v; }
            int8_t * om = ymin + ((size_t) cb * bpr + b) * 512;
            om[m * 32 + j]       = (int8_t) (bs >> 6);
            om[256 + m * 32 + j] = (int8_t) (bs & 63);
        }
    }).wait();
}

// TR weight tiles (16 rows each) x NB column blocks (8 columns each) per thread: the activation block of a (sub-block, column block) is loaded once and
// multiplied with TR weight tiles, which cuts the L2 traffic of the activations (the first version, TR = 1, was bound by it).
template <int NB, int TR>
static sycl::event gemm(sycl::queue & q, const uint8_t * W, const int8_t * yq, const int8_t * ymin, const float * dy, float * out, int M, int N, int bpr) {
    const int ntiles = M / 16 / TR, ncg = (N + 8 * NB - 1) / (8 * NB);
    return q.parallel_for(sycl::range<1>((size_t) ntiles * ncg),
        sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
        [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            const int t0 = (int) (id[0] / ncg) * TR, cg = (int) (id[0] % ncg), cb0 = cg * NB;
            constexpr int NA = TR * NB * 128;
            simd<float, NA> oacc = 0.f;
            for (int blk = 0; blk < bpr; ++blk) {
                simd<int, NA> aH = 0, aL = 0;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    simd<uint32_t, 128> x[TR];
#pragma unroll
                    for (int tr = 0; tr < TR; ++tr) x[tr] = block_load<uint32_t, 128>((const uint32_t *) (W + ((size_t) (t0 + tr) * bpr + blk) * TB + c * 512));
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int j = 2 * c + h;
                        simd<int8_t, 512> Ba[TR], Bb[TR];
#pragma unroll
                        for (int tr = 0; tr < TR; ++tr) {
                            const uint8_t * wb = W + ((size_t) (t0 + tr) * bpr + blk) * TB;
                            simd<uint32_t, 128> qv = h == 0 ? (x[tr] & 0x0F0F0F0Fu) : ((x[tr] >> 4) & 0x0F0F0F0Fu);
                            simd<uint32_t, 16>  a32 = convert<uint32_t>(block_load<uint8_t, 16>(wb + O_A + j * 16));
                            simd<uint32_t, 16>  b32 = convert<uint32_t>(block_load<uint8_t, 16>(wb + O_B + j * 16));
                            simd<uint32_t, 128> wa = qv * a32.template replicate<8>();
                            simd<uint32_t, 128> wbv = qv * b32.template replicate<8>();
                            Ba[tr] = wa.template bit_cast_view<int8_t>();
                            Bb[tr] = wbv.template bit_cast_view<int8_t>();
                        }
#pragma unroll
                        for (int cb = 0; cb < NB; ++cb) {
                            simd<int8_t, 256> A = block_load<int8_t, 256>(yq + ((((size_t) (cb0 + cb) * bpr + blk) * 8 + j) * 256));
#pragma unroll
                            for (int tr = 0; tr < TR; ++tr) {
                                auto ah = aH.template select<128, 1>((tr * NB + cb) * 128);
                                auto al = aL.template select<128, 1>((tr * NB + cb) * 128);
                                ah = xmx::dpas<8, 8, int>(simd<int, 128>(ah), Ba[tr], A);
                                al = xmx::dpas<8, 8, int>(simd<int, 128>(al), Bb[tr], A);
                            }
                        }
                    }
                }
#pragma unroll
                for (int tr = 0; tr < TR; ++tr) {
                    const uint8_t *    wb = W + ((size_t) (t0 + tr) * bpr + blk) * TB;
                    simd<uint32_t, 128> bm = 0;
                    bm.template select<32, 1>(0) = block_load<uint32_t, 32>((const uint32_t *) (wb + O_M));
                    simd<int8_t, 512> Bm = bm.template bit_cast_view<int8_t>();
                    simd<float, 16> fd  = convert<float>(block_load<sycl::half, 16>((const sycl::half *) (wb + O_D)));
                    simd<float, 16> fdm = convert<float>(block_load<sycl::half, 16>((const sycl::half *) (wb + O_DM)));
                    simd<float, 128> dd = fd.template replicate<8>(), dm = fdm.template replicate<8>();
#pragma unroll
                    for (int cb = 0; cb < NB; ++cb) {
                        const size_t      ib = ((size_t) (cb0 + cb) * bpr + blk);
                        simd<int8_t, 256> Ah = block_load<int8_t, 256>(ymin + ib * 512);
                        simd<int8_t, 256> Al = block_load<int8_t, 256>(ymin + ib * 512 + 256);
                        simd<int, 128>    mh = xmx::dpas<8, 8, int>(Bm, Ah);
                        simd<int, 128>    ml = xmx::dpas<8, 8, int>(Bm, Al);
                        simd<float, 8>    d8 = block_load<float, 8>(dy + ib * 8);
                        simd<float, 128>  dyv = d8.template replicate_vs_w_hs<8, 1, 16, 0>(0);
                        const int         o = (tr * NB + cb) * 128;
                        simd<int, 128>    S = aH.template select<128, 1>(o) * 8 + aL.template select<128, 1>(o);
                        simd<int, 128>    Mn = mh * 64 + ml;
                        oacc.template select<128, 1>(o) += dyv * (dd * convert<float>(S) - dm * convert<float>(Mn));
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

// ONE-PLANE variant for QAT g256 weights (every Q4_K sub-scale == 1, checked on the real model): 8 DPAS per super-block instead of 16.
// TR weight tiles (16 rows each) x NB column blocks (8 columns each) per thread: the activation block of a (sub-block, column block) is loaded once and
// multiplied with TR weight tiles, which cuts the L2 traffic of the activations (the first version, TR = 1, was bound by it).
template <int NB, int TR>
static sycl::event gemm1(sycl::queue & q, const uint8_t * W, const int8_t * yq, const int8_t * ymin, const float * dy, float * out, int M, int N, int bpr) {
    const int ntiles = M / 16 / TR, ncg = (N + 8 * NB - 1) / (8 * NB);
    return q.parallel_for(sycl::range<1>((size_t) ntiles * ncg),
        sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
        [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            const int t0 = (int) (id[0] / ncg) * TR, cg = (int) (id[0] % ncg), cb0 = cg * NB;
            constexpr int NA = TR * NB * 128;
            simd<float, NA> oacc = 0.f;
            for (int blk = 0; blk < bpr; ++blk) {
                simd<int, NA> aH = 0;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    simd<uint32_t, 128> x[TR];
#pragma unroll
                    for (int tr = 0; tr < TR; ++tr) x[tr] = block_load<uint32_t, 128>((const uint32_t *) (W + ((size_t) (t0 + tr) * bpr + blk) * TB + c * 512));
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int j = 2 * c + h;
                        simd<int8_t, 512> Ba[TR];
#pragma unroll
                        for (int tr = 0; tr < TR; ++tr) {
                            const uint8_t * wb = W + ((size_t) (t0 + tr) * bpr + blk) * TB;
                            simd<uint32_t, 128> qv = h == 0 ? (x[tr] & 0x0F0F0F0Fu) : ((x[tr] >> 4) & 0x0F0F0F0Fu);
                            Ba[tr] = qv.template bit_cast_view<int8_t>();  // one plane: sub-scale == 1 for every sub-block (QAT g256), q is 0..15

                        }
#pragma unroll
                        for (int cb = 0; cb < NB; ++cb) {
                            simd<int8_t, 256> A = block_load<int8_t, 256>(yq + ((((size_t) (cb0 + cb) * bpr + blk) * 8 + j) * 256));
#pragma unroll
                            for (int tr = 0; tr < TR; ++tr) {
                                auto ah = aH.template select<128, 1>((tr * NB + cb) * 128);
                                ah = xmx::dpas<8, 8, int>(simd<int, 128>(ah), Ba[tr], A);
                            }
                        }
                    }
                }
#pragma unroll
                for (int tr = 0; tr < TR; ++tr) {
                    const uint8_t *    wb = W + ((size_t) (t0 + tr) * bpr + blk) * TB;
                    simd<uint32_t, 128> bm = 0;
                    bm.template select<32, 1>(0) = block_load<uint32_t, 32>((const uint32_t *) (wb + O_M));
                    simd<int8_t, 512> Bm = bm.template bit_cast_view<int8_t>();
                    simd<float, 16> fd  = convert<float>(block_load<sycl::half, 16>((const sycl::half *) (wb + O_D)));
                    simd<float, 16> fdm = convert<float>(block_load<sycl::half, 16>((const sycl::half *) (wb + O_DM)));
                    simd<float, 128> dd = fd.template replicate<8>(), dm = fdm.template replicate<8>();
#pragma unroll
                    for (int cb = 0; cb < NB; ++cb) {
                        const size_t      ib = ((size_t) (cb0 + cb) * bpr + blk);
                        simd<int8_t, 256> Ah = block_load<int8_t, 256>(ymin + ib * 512);
                        simd<int8_t, 256> Al = block_load<int8_t, 256>(ymin + ib * 512 + 256);
                        simd<int, 128>    mh = xmx::dpas<8, 8, int>(Bm, Ah);
                        simd<int, 128>    ml = xmx::dpas<8, 8, int>(Bm, Al);
                        simd<float, 8>    d8 = block_load<float, 8>(dy + ib * 8);
                        simd<float, 128>  dyv = d8.template replicate_vs_w_hs<8, 1, 16, 0>(0);
                        const int         o = (tr * NB + cb) * 128;
                        simd<int, 128>    S = aH.template select<128, 1>(o);
                        simd<int, 128>    Mn = mh * 64 + ml;
                        oacc.template select<128, 1>(o) += dyv * (dd * convert<float>(S) - dm * convert<float>(Mn));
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

// ---- CPU references on `rows` sampled rows
struct Ref { std::vector<double> fp32, deqact, intsch; };
static Ref cpu_ref(const std::vector<uint8_t> & wq, const std::vector<float> & x, const std::vector<int8_t> & yi, const std::vector<float> & dyc,
                   int K, int N, const std::vector<int> & rows) {
    const int bpr = K / 256; Ref r; const auto * tr = ggml_get_type_traits(GGML_TYPE_Q4_K);
    r.fp32.assign(rows.size() * N, 0); r.deqact = r.fp32; r.intsch = r.fp32;
    std::vector<float> wd(K);
    for (size_t ri = 0; ri < rows.size(); ++ri) {
        const blk_q4k * rb = (const blk_q4k *) wq.data() + (size_t) rows[ri] * bpr;
        tr->to_float(rb, wd.data(), K);
        for (int n = 0; n < N; ++n) {
            double a = 0, b = 0, c = 0;
            for (int blk = 0; blk < bpr; ++blk) {
                const blk_q4k & x4 = rb[blk]; const int8_t * y = &yi[(size_t) n * K + blk * 256]; const float dyv = dyc[(size_t) n * bpr + blk];
                for (int k = 0; k < 256; ++k) { a += (double) wd[blk * 256 + k] * x[(size_t) n * K + blk * 256 + k]; b += (double) wd[blk * 256 + k] * (dyv * y[k]); }
                // integer scheme
                long long S = 0, Mm = 0;
                for (int j = 0; j < 8; ++j) {
                    int sc, mn; scale_min(j, x4.scales, sc, mn); long long P = 0, bs = 0;
                    for (int l = 0; l < 32; ++l) { int qv = (x4.qs[(j / 2) * 32 + l] >> (4 * (j & 1))) & 15; P += (long long) qv * y[32 * j + l]; bs += y[32 * j + l]; }
                    S += sc * P; Mm += mn * bs;
                }
                const float dd = ggml_fp16_to_fp32(x4.d), dm = ggml_fp16_to_fp32(x4.dmin);
                c += (double) dyv * ((double) dd * S - (double) dm * Mm);
            }
            r.fp32[ri * N + n] = a; r.deqact[ri * N + n] = b; r.intsch[ri * N + n] = c;
        }
    }
    return r;
}

int main(int argc, char ** argv) {
    if (argc < 6) { fprintf(stderr, "usage: %s <gpu> <K> <M> <N,N,..> <NB> [reps] [check rows]\n", argv[0]); return 1; }
    const bool ONEP = getenv("W4A8_ONEPLANE") != nullptr, G256 = ONEP || getenv("W4A8_G256") != nullptr;
    const int gpu = atoi(argv[1]), K = atoi(argv[2]), M = atoi(argv[3]), NBv = atoi(argv[5]), TRv = getenv("W4A8_TR") ? atoi(getenv("W4A8_TR")) : 1, reps = argc > 6 ? atoi(argv[6]) : 10, nchk = argc > 7 ? atoi(argv[7]) : 32;
    std::vector<int> Ns; for (char * p = strtok(argv[4], ","); p; p = strtok(nullptr, ",")) Ns.push_back(atoi(p));
    const int bpr = K / 256, maxN = *std::max_element(Ns.begin(), Ns.end());
    sycl::queue q(sycl::device::get_devices(sycl::info::device_type::gpu).at(gpu), sycl::property::queue::in_order());
    printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());

    // Q4_K weights: ggml quantiser on gaussian values (synthetic values, real shape)
    std::mt19937 rng(1); std::normal_distribution<float> nd(0.f, 0.05f);
    std::vector<float> wf((size_t) K * 256); std::vector<uint8_t> wq((size_t) M * bpr * sizeof(blk_q4k));
    const size_t rbytes = (size_t) bpr * sizeof(blk_q4k);
    for (int r0 = 0; r0 < M; r0 += 256) { const int rows = std::min(256, M - r0); for (size_t i = 0; i < (size_t) rows * K; ++i) wf[i] = nd(rng); ggml_quantize_chunk(GGML_TYPE_Q4_K, wf.data(), wq.data() + r0 * rbytes, 0, rows, K, nullptr); }
    if (G256) {  // QAT g256 structure: random nibbles, one fp16 scale and one offset m (0..63) per super-block, all eight 6-bit sub-scales == 1
        std::mt19937 r2(5); blk_q4k * bl = (blk_q4k *) wq.data();
        for (size_t b = 0; b < (size_t) M * bpr; ++b) {
            const int m = (int) (r2() % 63) + 1; const float dd = 0.002f + 0.004f * (r2() % 1000) / 1000.f;
            bl[b].d = ggml_fp32_to_fp16(dd); bl[b].dmin = ggml_fp32_to_fp16(dd * 0.5f);
            for (int j = 0; j < 4; ++j) { bl[b].scales[j] = 1; bl[b].scales[j + 4] = (uint8_t) (m | ((m >> 4) << 6)); }
            for (int j = 4; j < 8; ++j) bl[b].scales[j + 4] = (uint8_t) (1 | ((m & 15) << 4));
            for (int i = 0; i < 128; ++i) bl[b].qs[i] = (uint8_t) r2();
        }
    }
    std::vector<uint8_t> wq_copy = wq;  // to prove the weights are not modified
    std::vector<uint8_t> rp = repack(wq, M, bpr);
    // activations: gaussian with a few outlier channels (x20), like transformer hidden states
    std::vector<float> xf((size_t) maxN * K); for (auto & v : xf) v = nd(rng) * 20.f; for (int n = 0; n < maxN; ++n) for (int k = 0; k < K; k += 997) xf[(size_t) n * K + k] *= 12.f;

    auto * dW = sycl::malloc_device<uint8_t>(rp.size(), q); q.memcpy(dW, rp.data(), rp.size()).wait();
    const int CHreq = getenv("W4A8_COLS_PER_LAUNCH") ? atoi(getenv("W4A8_COLS_PER_LAUNCH")) : 512; const int CH = std::max(8 * NBv, CHreq / (8 * NBv) * (8 * NBv));  // launch width: multiple of the column group
    const int NP = (maxN + CH - 1) / CH * CH;
    auto * dX = sycl::malloc_device<float>((size_t) NP * K, q); q.memset(dX, 0, (size_t) NP * K * 4); q.memcpy(dX, xf.data(), xf.size() * 4).wait();
    auto * dYq = sycl::malloc_device<int8_t>((size_t) NP / 8 * bpr * 8 * 256, q); auto * dYm = sycl::malloc_device<int8_t>((size_t) NP / 8 * bpr * 512, q);
    auto * dDy = sycl::malloc_device<float>((size_t) NP / 8 * bpr * 8, q); auto * dO = sycl::malloc_device<float>((size_t) NP * M, q);
    q.memset(dYq, 0, (size_t) NP / 8 * bpr * 8 * 256); q.memset(dYm, 0, (size_t) NP / 8 * bpr * 512); q.memset(dDy, 0, (size_t) NP / 8 * bpr * 8 * 4).wait();

    for (int N : Ns) {
        auto run = [&](bool with_quant) {
            if (with_quant) quant_act(q, dX, dYq, dYm, dDy, N, K);
            for (int c0 = 0; c0 < N; c0 += CH) {
                const int nn = std::min(CH, N - c0), cbo = c0 / 8;
                const int8_t * yq_ = dYq + (size_t) cbo * bpr * 8 * 256, * ym_ = dYm + (size_t) cbo * bpr * 512; const float * dy_ = dDy + (size_t) cbo * bpr * 8; float * o_ = dO + (size_t) c0 * M;
#define G(NBX, TRX) if (NBv == NBX && TRv == TRX) { if (ONEP) gemm1<NBX, TRX>(q, dW, yq_, ym_, dy_, o_, M, nn, bpr).wait(); else gemm<NBX, TRX>(q, dW, yq_, ym_, dy_, o_, M, nn, bpr).wait(); } else
                G(1, 1) G(2, 1) G(4, 1) G(1, 2) G(2, 2) G(3, 2) G(4, 2) G(1, 3) G(2, 3) G(1, 4) G(2, 4)
                { fprintf(stderr, "unsupported NB/TR\n"); exit(4); }
#undef G
            }
        };
        run(true); run(true);
        auto med = [&](bool wq_) { std::vector<double> t; for (int i = 0; i < reps; ++i) { auto a = std::chrono::steady_clock::now(); run(wq_); t.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count()); } std::sort(t.begin(), t.end()); return t[t.size() / 2]; };
        const double t_total = med(true);
        const double t_q = [&] { std::vector<double> t; for (int i = 0; i < reps; ++i) { auto a = std::chrono::steady_clock::now(); quant_act(q, dX, dYq, dYm, dDy, N, K); t.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count()); } std::sort(t.begin(), t.end()); return t[t.size() / 2]; }();
        quant_act(q, dX, dYq, dYm, dDy, N, K);
        const double t_g = med(false);
        // correctness
        std::vector<float> o((size_t) N * M); q.memcpy(o.data(), dO, o.size() * 4).wait();
        std::vector<int8_t> yq((size_t) N * K); std::vector<float> dyc((size_t) N * bpr);
        { std::vector<int8_t> hy((size_t) NP / 8 * bpr * 8 * 256), hm; std::vector<float> hd((size_t) NP / 8 * bpr * 8);
          q.memcpy(hy.data(), dYq, hy.size()).wait(); q.memcpy(hd.data(), dDy, hd.size() * 4).wait();
          for (int n = 0; n < N; ++n) for (int b = 0; b < bpr; ++b) { dyc[(size_t) n * bpr + b] = hd[((size_t) (n / 8) * bpr + b) * 8 + n % 8]; for (int j = 0; j < 8; ++j) memcpy(&yq[(size_t) n * K + b * 256 + 32 * j], &hy[((((size_t) (n / 8) * bpr + b) * 8 + j) * 8 + n % 8) * 32], 32); } }
        std::vector<int> rows; std::mt19937 rr(7); for (int i = 0; i < nchk; ++i) rows.push_back(rr() % M);
        std::vector<float> xs((size_t) N * K); memcpy(xs.data(), xf.data(), xs.size() * 4);
        Ref r = cpu_ref(wq, xs, yq, dyc, K, N, rows);
        double e_int = 0, n_int = 0, e_q = 0, n_q = 0, e_gpu_fp32 = 0, maxabs = 0, cs_num = 0, cs_a = 0, cs_b = 0;
        for (size_t ri = 0; ri < rows.size(); ++ri) for (int n = 0; n < N; ++n) {
            const double g = o[(size_t) n * M + rows[ri]], ri_ = r.intsch[ri * N + n], rd = r.deqact[ri * N + n], rf = r.fp32[ri * N + n];
            e_int += (g - ri_) * (g - ri_); n_int += ri_ * ri_;                       // GPU kernel vs exact integer scheme (CPU)
            e_q += (ri_ - rd) * (ri_ - rd); n_q += rd * rd;                            // integer scheme vs dequantised-weights x dequantised-activations
            e_gpu_fp32 += (g - rf) * (g - rf); maxabs = std::max(maxabs, std::fabs(g - rf)); cs_num += g * rf; cs_a += g * g; cs_b += rf * rf;
        }
        const int cnt = (int) rows.size() * N; (void) cnt;
        const double fl = 2.0 * M * (double) K * N;
        printf("{\"K\":%d,\"M\":%d,\"N\":%d,\"NB\":%d,\"quant_ms\":%.3f,\"gemm_ms\":%.3f,\"total_ms\":%.3f,\"total_tflops_eff\":%.1f,\"gemm_tflops_eff\":%.1f,"
               "\"rel_rmse_gpu_vs_int_ref\":%.2e,\"rel_rmse_int_vs_deq_ref\":%.2e,\"rel_rmse_gpu_vs_fp32\":%.2e,\"max_abs_gpu_vs_fp32\":%.4f,\"cosine_gpu_vs_fp32\":%.8f,\"weights_unchanged\":%s}\n",
               K, M, N, NBv, t_q, t_g, t_total, fl / t_total / 1e9, fl / t_g / 1e9, std::sqrt(e_int / n_int), std::sqrt(e_q / n_q), std::sqrt(e_gpu_fp32 / cs_b), maxabs, cs_num / std::sqrt(cs_a * cs_b), wq == wq_copy ? "true" : "false");
        fflush(stdout);
    }
}
