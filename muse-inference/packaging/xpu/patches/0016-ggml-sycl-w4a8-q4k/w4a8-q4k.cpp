// Original work of this repository (XeMuseGlimmer). The one-plane g256 decomposition and the "offset via activation sums" correction are the
// same algebra as B-Line's "QAT correction" (https://github.com/nxtlvlyt/b-line, commit ceb4590, src/kernels/gemm/onednn_pf.cpp, Apache-2.0);
// no B-Line code is copied. See docs/bline_port/PORT_LOG.md.
#include "w4a8-q4k.hpp"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sys/stat.h>
#include <cstdio>
#include <array>
#include <chrono>
#include <cmath>
#include <map>
#include <mutex>
#include <string>
#include <vector>
#include <unordered_map>

using namespace sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

namespace {
float * g_chk_dev = nullptr; size_t g_chk_n = 0; std::string g_chk_name; double g_chk_ratio = 0, g_chk_frac = 0; bool g_chk_valid = false;
std::mutex g_mu;
std::unordered_map<const void *, bool> g_eligible;

bool env_on() { static const bool v = getenv("GGML_SYCL_W4A8") && atoi(getenv("GGML_SYCL_W4A8")) != 0; return v; }
int  env_int(const char * n, int d) { const char * e = getenv(n); return e ? atoi(e) : d; }

// activations f32 [N][K] -> int8 in the DPAS B-operand order [cb16][blk][j][k/4][col16][4]; one scale per group of 256/NG values (NG groups per 256-block):
// dyg[(cb*bpr+blk)*NG*16 + g*16 + col], and ysd = sum_g dy_g * (sum of the group's int8 values) per (col, block) for the offset term.
template <int NG>
void quant_act16(dpct::queue_ptr q, const float * x, int8_t * yq, float * dyg, float * ysd, int N, int K) {
    const int bpr = K / 256;
    q->parallel_for(sycl::range<1>((size_t) N * bpr), [=](sycl::id<1> id) {
        const int n = (int) (id[0] / bpr), b = (int) (id[0] % bpr), cb = n / 16, m = n % 16;
        const float * p = x + (size_t) n * K + (size_t) b * 256;
        constexpr int GL = 256 / NG;
        float acc = 0.f;
        for (int g = 0; g < NG; ++g) {
            float amax = 0.f;
            for (int i = 0; i < GL; ++i) amax = sycl::fmax(amax, sycl::fabs(p[g * GL + i]));
            const float is = amax > 0.f ? 127.f / amax : 0.f, d = amax / 127.f; int tot = 0;
            dyg[(((size_t) cb * bpr + b) * NG + g) * 16 + m] = d;
            for (int i = 0; i < GL; ++i) {
                const int k = g * GL + i, j = k / 32, kk = (k % 32) / 4, t = k % 4;
                int v = (int) sycl::rint(p[k] * is); v = sycl::clamp(v, -127, 127);
                yq[(((size_t) cb * bpr + b) * 8 + j) * 512 + (kk * 16 + m) * 4 + t] = (int8_t) v; tot += v;
            }
            acc += d * (float) tot;
        }
        ysd[((size_t) cb * bpr + b) * 16 + m] = acc;
    });
}

// W: planar reordered Q4_K: [nb*128 qs][nb*12 scales][nb*4 (d,dmin) half2]; row r, block b -> ib = r*bpr + b
template <int RG, int CB, int NG>
void gemm(dpct::queue_ptr q, const uint8_t * W, int64_t nb, const int8_t * yq, const float * dy, const float * ys, float * out, int M, int N, int bpr) {
    const int ntiles = M / 8 / RG, ncg = (N + 16 * CB - 1) / (16 * CB);
    const uint8_t * Sc = W + nb * 128; const uint8_t * Dm = W + nb * 140;
    q->parallel_for(sycl::range<1>((size_t) ntiles * ncg),
        sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>},
        [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            const int t0 = (int) (id[0] / ncg) * RG, cg = (int) (id[0] % ncg), cb0 = cg * CB;
            simd<float, RG * CB * 128> oacc = 0.f;
            for (int blk = 0; blk < bpr; ++blk) {
                simd<uint32_t, 256> rqa[RG]; simd<float, 8> ddv[RG], dmv[RG];
#pragma unroll
                for (int rg = 0; rg < RG; ++rg) {
                    simd<uint32_t, 8> ibv = (uint32_t) (((t0 + rg) * 8) * (int64_t) bpr + blk) + simd<uint32_t, 8>(0, 1) * (uint32_t) bpr;
                    simd<uint32_t, 8> dm2 = gather<uint32_t, 8>((const uint32_t *) Dm, ibv * 4u);          // (d, dmin) half2 of the 8 rows' blocks, one message
                    simd<uint32_t, 8> s4  = gather<uint32_t, 8>((const uint32_t *) (Sc + 4), ibv * 12u);   // scales bytes 4..7; byte 0 = sub-min 0
#pragma unroll
                    for (int n = 0; n < 8; ++n)
                        rqa[rg].template select<32, 1>(n * 32) = block_load<uint32_t, 32>((const uint32_t *) (W + ((int64_t) (t0 + rg) * 8 + n) * bpr * 128 + (int64_t) blk * 128));
                    simd<uint16_t, 8> hd16 = dm2 & 0xFFFFu, hm16 = dm2 >> 16;
                    simd<sycl::half, 8> hd = hd16.template bit_cast_view<sycl::half>(), hm = hm16.template bit_cast_view<sycl::half>();
                    simd<uint32_t, 8> m6 = s4 & 63u;
                    ddv[rg] = convert<float>(hd);
                    dmv[rg] = convert<float>(hm) * convert<float>(m6);
                }
                simd<int, 128> aH[RG * CB];
#pragma unroll
                for (int i = 0; i < RG * CB; ++i) aH[i] = 0;
#pragma unroll
                for (int c = 0; c < 4; ++c)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int j = 2 * c + h;
                        simd<int8_t, 256> A[RG];
#pragma unroll
                        for (int rg = 0; rg < RG; ++rg) {
                            simd<uint32_t, 64> v = rqa[rg].template bit_cast_view<uint32_t, 8, 32>().template select<8, 1, 8, 1>(0, c * 8);
                            simd<uint32_t, 64> w = h == 0 ? (v & 0x0F0F0F0Fu) : ((v >> 4) & 0x0F0F0F0Fu);
                            A[rg] = w.template bit_cast_view<int8_t>();
                        }
#pragma unroll
                        for (int cb = 0; cb < CB; ++cb) {
                            simd<int8_t, 512> B = block_load<int8_t, 512>(yq + (((size_t) (cb0 + cb) * bpr + blk) * 8 + j) * 512);
#pragma unroll
                            for (int rg = 0; rg < RG; ++rg) aH[rg * CB + cb] = xmx::dpas<8, 8, int>(aH[rg * CB + cb], B, A[rg]);
                        }
                        if ((j + 1) % (8 / NG) == 0) {  // end of an activation group: scale and fold into the float accumulator, restart the integer one
                            const int g = j / (8 / NG);
#pragma unroll
                            for (int cb = 0; cb < CB; ++cb) {
                                simd<float, 16> dyc = block_load<float, 16>(dy + (((size_t) (cb0 + cb) * bpr + blk) * NG + g) * 16);
                                simd<float, 128> dyv = dyc.template replicate<8>();
#pragma unroll
                                for (int rg = 0; rg < RG; ++rg) {
                                    oacc.template select<128, 1>((rg * CB + cb) * 128) += dyv * (ddv[rg].template replicate_vs_w_hs<8, 1, 16, 0>(0) * convert<float>(aH[rg * CB + cb]));
                                    aH[rg * CB + cb] = 0;
                                }
                            }
                        }
                    }
#pragma unroll
                for (int cb = 0; cb < CB; ++cb) {
                    const size_t ib = (size_t) (cb0 + cb) * bpr + blk;
                    simd<float, 16> ysc = block_load<float, 16>(ys + ib * 16);
                    simd<float, 128> ysv = ysc.template replicate<8>();
#pragma unroll
                    for (int rg = 0; rg < RG; ++rg) oacc.template select<128, 1>((rg * CB + cb) * 128) -= dmv[rg].template replicate_vs_w_hs<8, 1, 16, 0>(0) * ysv;
                }
            }
#pragma unroll
            for (int rg = 0; rg < RG; ++rg)
#pragma unroll
                for (int cb = 0; cb < CB; ++cb)
#pragma unroll
                    for (int m = 0; m < 16; ++m) {
                        const int col = (cb0 + cb) * 16 + m;
                        if (col < N) block_store<float, 8>(out + (size_t) col * M + (t0 + rg) * 8, oacc.template select<8, 16>((rg * CB + cb) * 128 + m));
                    }
        });
}
}  // namespace

void ggml_sycl_w4a8_register_q4k(const void * data_device, int64_t nblocks, dpct::queue_ptr stream) {
    if (!env_on()) return;
    const uint8_t * W = (const uint8_t *) data_device;
    int * bad = sycl::malloc_device<int>(1, *stream); stream->memset(bad, 0, sizeof(int));
    const uint8_t * Sc = W + nblocks * 128;
    stream->parallel_for(sycl::range<1>((size_t) nblocks), [=](sycl::id<1> id) {
        const uint8_t * s = Sc + id[0] * 12; bool ok = true; int mn0 = 0;
        for (int j = 0; j < 8; ++j) {
            int sc, mn;
            if (j < 4) { sc = s[j] & 63; mn = s[j + 4] & 63; } else { sc = (s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4); mn = (s[j + 4] >> 4) | ((s[j] >> 6) << 4); }
            if (j == 0) mn0 = mn;
            ok = ok && sc == 1 && mn == mn0;
        }
        if (!ok) sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::device>(*bad).fetch_add(1);
    }).wait();
    int h = 0; stream->memcpy(&h, bad, sizeof(int)).wait(); sycl::free(bad, *stream);
    std::lock_guard<std::mutex> lk(g_mu); g_eligible[data_device] = (h == 0);
    if (h) GGML_LOG_WARN("w4a8: tensor %p has %d ineligible super-blocks, using the normal path\n", data_device, h);
}

// Per-weight selection (env GGML_SYCL_W4A8_SEL): rules "types@layers" joined by ';', e.g. "gate,up@0-51;down@8-43;q,k,v,o@20-30".
// types: q k v o ag (attention gate) gate up down; layers: lo-hi or a single index or '*'. A weight (identified by its tensor name,
// 'layers.N.<module>') is used by the W4A8 path iff a rule matches. Unset = every weight passes the shape filters.
struct SelRule { unsigned types; int lo, hi; };
static std::vector<SelRule> parse_sel(const char * e) {
    std::vector<SelRule> out; std::string s(e); size_t pos = 0;
    while (pos <= s.size()) {
        size_t nx = s.find(';', pos); std::string r = s.substr(pos, nx == std::string::npos ? std::string::npos : nx - pos); pos = nx == std::string::npos ? s.size() + 1 : nx + 1;
        if (r.empty()) continue; size_t at = r.find('@'); std::string ty = r.substr(0, at), ly = at == std::string::npos ? "*" : r.substr(at + 1);
        unsigned m = 0; size_t p2 = 0;
        while (p2 <= ty.size()) { size_t c = ty.find(',', p2); std::string t = ty.substr(p2, c == std::string::npos ? std::string::npos : c - p2); p2 = c == std::string::npos ? ty.size() + 1 : c + 1;
            static const char * names[] = {"q", "k", "v", "o", "ag", "gate", "up", "down"}; for (int i = 0; i < 8; ++i) if (t == names[i]) m |= 1u << i; if (t == "all") m = 255; }
        int lo = 0, hi = 1 << 20; if (ly != "*") { lo = atoi(ly.c_str()); size_t d = ly.find('-'); hi = d == std::string::npos ? lo : atoi(ly.c_str() + d + 1); }
        out.push_back({m, lo, hi});
    }
    return out;
}
static bool weight_selected(const ggml_tensor * w) {
    // GGML_SYCL_W4A8_SEL: rules inline; GGML_SYCL_W4A8_SELFILE: rules in a file that is re-read whenever it changes (lets a driver switch the
    // configuration between requests of one resident process).
    static const char * e = getenv("GGML_SYCL_W4A8_SEL"); static const char * f = getenv("GGML_SYCL_W4A8_SELFILE"); if (!e && !f) return true;
    static std::mutex mu; static std::vector<SelRule> rules; static bool loaded = false; static long long stamp = -1; static std::unordered_map<const void *, bool> memo;
    {
        std::lock_guard<std::mutex> lk(mu);
        if (f) {
            struct stat sb; long long st = stat(f, &sb) == 0 ? (long long) sb.st_mtim.tv_sec * 1000000000LL + sb.st_mtim.tv_nsec + sb.st_size : -2;
            if (st != stamp) { stamp = st; std::string txt; if (FILE * fp = fopen(f, "r")) { char b[4096]; size_t n; while ((n = fread(b, 1, sizeof b, fp)) > 0) txt.append(b, n); fclose(fp); } while (!txt.empty() && (txt.back() == '\n' || txt.back() == ' ')) txt.pop_back(); rules = parse_sel(txt.c_str()); memo.clear(); loaded = true; }
        } else if (!loaded) { rules = parse_sel(e); loaded = true; }
        auto it = memo.find(w->data); if (it != memo.end()) return it->second;
    }
    const std::string n(w->name); int layer = -1, type = -1; size_t l = n.find("layers."); if (l != std::string::npos) layer = atoi(n.c_str() + l + 7);
    if (n.find("self_attn.q_proj") != std::string::npos) type = 0; else if (n.find("self_attn.k_proj") != std::string::npos) type = 1; else if (n.find("self_attn.v_proj") != std::string::npos) type = 2;
    else if (n.find("self_attn.o_proj") != std::string::npos) type = 3; else if (n.find("self_attn.gate") != std::string::npos) type = 4; else if (n.find("mlp.gate") != std::string::npos) type = 5;
    else if (n.find("mlp.up_proj") != std::string::npos) type = 6; else if (n.find("mlp.down_proj") != std::string::npos) type = 7;
    bool ok = false; for (const auto & r : rules) if (type >= 0 && (r.types >> type & 1) && layer >= r.lo && layer <= r.hi) ok = true;
    std::lock_guard<std::mutex> lk(mu); memo[w->data] = ok; return ok;
}

bool ggml_sycl_w4a8_q4k_try(ggml_backend_sycl_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    if (!env_on() || src0->type != GGML_TYPE_Q4_K || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    static const int minN = env_int("GGML_SYCL_W4A8_MIN_N", 48), maxN = env_int("GGML_SYCL_W4A8_MAX_N", 384);
    const int64_t K = src0->ne[0], M = src0->ne[1], N = src1->ne[1];
    static const int minM = env_int("GGML_SYCL_W4A8_MIN_M", 0), maxM = env_int("GGML_SYCL_W4A8_MAX_M", 1 << 30);
    static const int minK = env_int("GGML_SYCL_W4A8_MIN_K", 0), maxK = env_int("GGML_SYCL_W4A8_MAX_K", 1 << 30);
    if (M < minM || M > maxM || K < minK || K > maxK) return false;
    if (!weight_selected(src0)) return false;
    if (N < minN || N > maxN || src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 || K % 256 || M % 8) return false;
    if (src1->nb[0] != 4 || src1->nb[1] != (size_t) K * 4 || !ggml_is_contiguous(dst) || dst->ne[0] != M) return false;
    ggml_tensor_extra_gpu * extra = static_cast<ggml_tensor_extra_gpu *>(src0->extra);
    if (!extra || !extra->optimized_feature.reorder) return false;
    { std::lock_guard<std::mutex> lk(g_mu); auto it = g_eligible.find(src0->data); if (it == g_eligible.end() || !it->second) return false; }
    static const bool names = getenv("GGML_SYCL_W4A8_NAMES") != nullptr;  // debug: first sighting of every weight (name, shape, ordinal)
    if (names) { static std::map<const void *, int> seen; if (seen.emplace(src0->data, (int) seen.size()).second) GGML_LOG_INFO("w4a8 weight #%d name '%s' M=%lld K=%lld N=%lld\n", (int) seen.size() - 1, src0->name, (long long) M, (long long) K, (long long) N); }
    const int bpr = (int) (K / 256); const int64_t nb = M * bpr; const int n = (int) N; const int nbg = (n + 15) / 16;
    ggml_sycl_pool_alloc<int8_t> yq(ctx.pool(), (size_t) nbg * bpr * 8 * 512);
    static const int GS = env_int("GGML_SYCL_W4A8_GROUPS", 1);  // activation scale groups per 256-block: 1 (per 256), 2 (128), 4 (64), 8 (32)
    ggml_sycl_pool_alloc<float>  dy(ctx.pool(), (size_t) nbg * bpr * 16 * 8), ys(ctx.pool(), (size_t) nbg * bpr * 16);
    dpct::queue_ptr q = ctx.stream();
    static const bool tm = getenv("GGML_SYCL_W4A8_TIME") != nullptr;  // debug: synchronous per-call timing (quant, gemm) summed per M
    using clk = std::chrono::steady_clock; clk::time_point t0, t1, t2;
    if (tm) { q->wait(); t0 = clk::now(); }
    if (GS == 8) quant_act16<8>(q, (const float *) src1->data, yq.get(), dy.get(), ys.get(), n, (int) K); else if (GS == 4) quant_act16<4>(q, (const float *) src1->data, yq.get(), dy.get(), ys.get(), n, (int) K);
    else if (GS == 2) quant_act16<2>(q, (const float *) src1->data, yq.get(), dy.get(), ys.get(), n, (int) K); else quant_act16<1>(q, (const float *) src1->data, yq.get(), dy.get(), ys.get(), n, (int) K);
    if (tm) { q->wait(); t1 = clk::now(); }
    const uint8_t * W = (const uint8_t *) src0->data; float * out = (float *) dst->data;
    static const bool check = getenv("GGML_SYCL_W4A8_CHECK") != nullptr;  // debug: write to a side buffer, let the normal path fill dst, compare
    static std::string chk_name; static double chk_ratio = 0, chk_frac = 0;
    if (check) {
        chk_name = src0->name; std::vector<float> h((size_t) K * N); q->wait(); q->memcpy(h.data(), src1->data, h.size() * 4).wait();
        double mx_ratio = 0; size_t big = 0, blocks = 0;  // per (token, 256-block): max|x| / rms
        for (int64_t t = 0; t < N; ++t) for (int64_t b = 0; b < K / 256; ++b) { const float * x = h.data() + t * K + b * 256; double ss = 0, mx = 0; for (int i = 0; i < 256; ++i) { ss += (double) x[i] * x[i]; mx = std::max(mx, (double) std::fabs(x[i])); } const double r = mx / std::sqrt(ss / 256 + 1e-30); mx_ratio = std::max(mx_ratio, r); big += r > 8.0; ++blocks; }
        chk_ratio = mx_ratio; chk_frac = (double) big / blocks; g_chk_name = chk_name; g_chk_ratio = chk_ratio; g_chk_frac = chk_frac; g_chk_valid = true;
    }
    if (check) { if (g_chk_dev) sycl::free(g_chk_dev, *q); g_chk_n = (size_t) M * N; g_chk_dev = sycl::malloc_device<float>(g_chk_n, *q); out = g_chk_dev; }
#define DISPATCH(NGV) if (GS == NGV) { \
        if (n <= 16) gemm<1, 1, NGV>(q, W, nb, yq.get(), dy.get(), ys.get(), out, (int) M, n, bpr); \
        else if (n <= 160 || M % 16) gemm<1, 2, NGV>(q, W, nb, yq.get(), dy.get(), ys.get(), out, (int) M, n, bpr); \
        else gemm<2, 4, NGV>(q, W, nb, yq.get(), dy.get(), ys.get(), out, (int) M, n, bpr); }
    DISPATCH(1) else DISPATCH(2) else DISPATCH(4) else DISPATCH(8)
#undef DISPATCH
    if (tm) {
        q->wait(); t2 = clk::now(); static std::map<std::pair<long, long>, std::array<double, 3>> acc; static int calls = 0;
        auto & a = acc[{(long) M, (long) N}]; a[0] += std::chrono::duration<double, std::milli>(t1 - t0).count(); a[1] += std::chrono::duration<double, std::milli>(t2 - t1).count(); a[2] += 1;
        if (++calls % 2000 == 0) for (auto & kv : acc) GGML_LOG_INFO("w4a8 time: M=%ld N=%ld calls %.0f quant %.3f ms gemm %.3f ms (mean)\n", kv.first.first, kv.first.second, kv.second[2], kv.second[0] / kv.second[2], kv.second[1] / kv.second[2]);
    }
    if (check) return false;
    return true;
}

void ggml_sycl_w4a8_check_compare(dpct::queue_ptr q, const ggml_tensor * dst) {
    if (!g_chk_dev || !g_chk_valid) return;
    g_chk_valid = false;
    std::vector<float> a(g_chk_n), b(g_chk_n); q->wait();
    q->memcpy(a.data(), g_chk_dev, g_chk_n * 4).wait(); q->memcpy(b.data(), dst->data, g_chk_n * 4).wait();
    double e = 0, n = 0, dot = 0, aa = 0;
    for (size_t i = 0; i < g_chk_n; ++i) { e += (double) (a[i] - b[i]) * (a[i] - b[i]); n += (double) b[i] * b[i]; dot += (double) a[i] * b[i]; aa += (double) a[i] * a[i]; }
    static int cnt = 0;
    if (cnt++ < 1000000) GGML_LOG_INFO("w4a8 check: name %s M=%lld N=%lld rel_rmse %.3e cos %.6f act_max_over_rms %.2f frac_blocks_gt8 %.4f\n", g_chk_name.c_str(), (long long) dst->ne[0], (long long) dst->ne[1], std::sqrt(e / n), dot / std::sqrt(aa * n + 1e-30), g_chk_ratio, g_chk_frac);
}
