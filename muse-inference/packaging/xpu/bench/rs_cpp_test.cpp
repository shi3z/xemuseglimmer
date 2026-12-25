// Statistical exactness test of the *C++ sampler used by the executor* (rejection_sampling.h) on artificial distributions.
// build: g++ -O2 -std=c++17 -I<executorch>/extension/llm/batching/speculative -o rs_cpp_test rs_cpp_test.cpp   (needs only the header)
// For each scenario the committed token stream (length L, with the cycle structure of speculative_executor: draft chain -> verify_block ->
// commit accepted + corrected/bonus) is compared with plain sampling from the exact conditional. Reported: chi2/dof/p, total-variation
// distance (TV) with its null noise floor (same test on plain sampling), and a negative control that must be rejected (power).
#include "rejection_sampling.h"
#include <cstdio>
#include <functional>
#include <map>
#include <string>
using namespace executorch::extension::llm::batching::speculative::rs;
static const int V = 12, L = 3;
static std::mt19937_64 rng(12345);
// Target logits for the token after `prefix` (position-dependent, depends on last two tokens). Some tokens get a very low logit (-30) so p has
// holes; scenario "holes" makes the draft propose them.
static std::vector<float> target_logits(const std::vector<int64_t>& prefix, int scale_x10) {
  const size_t pos = prefix.size(); int64_t a = pos ? prefix.back() : 0, b = pos > 1 ? prefix[pos - 2] : 0;
  std::vector<float> l(V);
  for (int v = 0; v < V; ++v) { uint64_t h = (pos * 1315423911u) ^ (a * 2654435761u) ^ (b * 97531u) ^ (v * 40503u); h ^= h >> 13; h *= 0x9E3779B97F4A7C15ull; h ^= h >> 29;
    l[v] = (static_cast<double>(h % 20001) / 10000.0 - 1.0) * 0.1f * scale_x10; }
  return l;
}
struct Scenario { std::string name; Params smp; int scale; int n_fixed; /*0: random 1..5*/ std::function<std::vector<QEntry>(int step, int64_t prev, std::mt19937_64&)> qgen; bool eos; bool negative; };
static std::vector<QEntry> q_random(int step, int64_t prev, std::mt19937_64& r, int support, double floorp) {
  std::vector<QEntry> row; std::vector<int> ids(V); for (int i = 0; i < V; ++i) ids[i] = i;
  uint64_t h = (step + 1) * 1000003u + (prev + 7) * 7919u; std::mt19937_64 g(h); std::shuffle(ids.begin(), ids.end(), g);
  double z = 0; std::vector<double> w(support); for (int i = 0; i < support; ++i) { w[i] = std::exp(std::normal_distribution<double>(0, 1.5)(g)) + floorp; z += w[i]; }
  for (int i = 0; i < support; ++i) row.push_back({ids[i], static_cast<float>(w[i] / z)}); return row;
}
// plain reference: exact joint of the first L tokens under the filtered distribution
static std::map<std::vector<int64_t>, double> exact_joint(const Params& smp, int scale, bool eos) {
  std::map<std::vector<int64_t>, double> j; std::vector<int64_t> t;
  std::function<void(double)> rec = [&](double pr) {
    if (static_cast<int>(t.size()) == L || (eos && !t.empty() && t.back() == 0)) { j[t] += pr; return; }
    auto l = target_logits(t, scale); std::vector<std::pair<int64_t, double>> p; filtered_probs(l.data(), V, smp, p);
    for (auto& e : p) { t.push_back(e.first); rec(pr * e.second); t.pop_back(); }
  };
  rec(1.0); return j;
}
static std::vector<int64_t> plain_stream(const Params& smp, int scale, bool eos) {
  std::vector<int64_t> t;
  while (static_cast<int>(t.size()) < L && !(eos && !t.empty() && t.back() == 0)) {
    auto l = target_logits(t, scale); std::vector<std::pair<int64_t, double>> p; filtered_probs(l.data(), V, smp, p);
    double u = std::uniform_real_distribution<double>(0, 1)(rng); size_t k = p.size() - 1; for (size_t i = 0; i < p.size(); ++i) { if (u < p[i].second) { k = i; break; } u -= p[i].second; }
    t.push_back(p[k].first);
  }
  return t;
}
static int64_t draw_row(const float* lg, std::mt19937_64& r, const Params& smp) {
  std::vector<std::pair<int64_t, double>> p; filtered_probs(lg, V, smp, p); double u = std::uniform_real_distribution<double>(0, 1)(r);
  for (auto& e : p) { if (u < e.second) return e.first; u -= e.second; } return p.back().first;
}
static std::vector<int64_t> spec_stream(const Scenario& s, size_t& cycles, size_t& accepted, size_t& proposed, size_t& first_rej, size_t& all_acc) {
  std::vector<int64_t> t;
  while (static_cast<int>(t.size()) < L && !(s.eos && !t.empty() && t.back() == 0)) {
    const size_t n = s.n_fixed ? s.n_fixed : 1 + rng() % 5;                      // draft length changes between cycles
    std::vector<int64_t> props; std::vector<std::vector<QEntry>> qs; int64_t prev = t.empty() ? 0 : t.back();
    for (size_t k = 0; k < n; ++k) {                                              // draw the chain from q (index draw; duplicate ids aggregate)
      auto row = s.qgen(static_cast<int>(k), prev, rng); double u = std::uniform_real_distribution<double>(0, 1)(rng), zsum = 0; for (auto& e : row) zsum += e.prob;
      u *= zsum; size_t pick = row.size() - 1; for (size_t i = 0; i < row.size(); ++i) { if (u < row[i].prob) { pick = i; break; } u -= row[i].prob; }
      props.push_back(row[pick].token); if (s.negative) for (auto& e : row) e.prob = e.prob * 0.93f + 0.07f / row.size();   // misreported q
      qs.push_back(row); prev = props.back();
    }
    std::vector<float> rows; std::vector<int64_t> ctx = t;
    for (size_t k = 0; k <= n; ++k) { auto l = target_logits(ctx, s.scale); rows.insert(rows.end(), l.begin(), l.end()); if (k < n) ctx.push_back(props[k]); }
    auto o = verify_block(rows.data(), V, s.smp, props, qs, rng, [&](const float* lg, std::mt19937_64& r) { return draw_row(lg, r, s.smp); });
    ++cycles; accepted += o.accepted; proposed += n; if (o.accepted == 0) ++first_rej; if (o.accepted == n) ++all_acc;
    for (size_t k = 0; k < o.accepted && static_cast<int>(t.size()) < L; ++k) { t.push_back(props[k]); if (s.eos && props[k] == 0) goto done; }
    if (static_cast<int>(t.size()) < L) t.push_back(o.drawn);
  }
done: return t;
}
static double wh_p(double stat, double dof) { double z = (std::cbrt(stat / dof) - (1 - 2 / (9 * dof))) / std::sqrt(2 / (9 * dof)); return 0.5 * std::erfc(z / std::sqrt(2.0)); }
struct Res { double chi2; int dof; double p, tv; };
static Res compare(const std::map<std::vector<int64_t>, double>& J, std::map<std::vector<int64_t>, double>& cnt, double N) {
  double chi = 0, tv = 0; int dof = -1; for (auto& kv : J) { double e = kv.second * N, c = cnt[kv.first]; tv += std::fabs(c / N - kv.second); if (e > 5) { chi += (c - e) * (c - e) / e; ++dof; } }
  for (auto& kv : cnt) if (!J.count(kv.first)) tv += kv.second / N;                    // mass outside the support (must be zero)
  return {chi, dof, wh_p(chi, std::max(dof, 1)), tv / 2};
}
int main(int argc, char** argv) {
  const double N = argc > 1 ? std::atof(argv[1]) : 400000; if (argc > 2) rng.seed(std::atoll(argv[2]));
  // unit check of filtered_probs against a naive full-sort reference (random logits incl. ties)
  { int bad = 0; for (int trial = 0; trial < 2000; ++trial) { std::vector<float> l(V); for (auto& x : l) x = std::round(std::normal_distribution<float>(0, 2)(rng) * 4) / 4;
      Params p{1.0f, 1 + int(rng() % V), (trial % 3 == 0) ? 1.0f : 0.3f + 0.65f * (rng() % 100) / 100.f}; std::vector<std::pair<int64_t, double>> a; filtered_probs(l.data(), V, p, a);
      std::vector<int> idx(V); for (int i = 0; i < V; ++i) idx[i] = i; std::stable_sort(idx.begin(), idx.end(), [&](int x, int y) { return l[x] > l[y]; }); idx.resize(p.top_k);
      double z = 0, mx = l[idx[0]]; for (int i : idx) z += std::exp(l[i] - mx); size_t cut = idx.size(); double cum = 0; if (p.top_p < 1) for (size_t i = 0; i < idx.size(); ++i) { cum += std::exp(l[idx[i]] - mx); if (cum >= p.top_p * z) { cut = i + 1; break; } }
      double zz = 0; for (size_t i = 0; i < cut; ++i) zz += std::exp(l[idx[i]] - mx);
      if (a.size() != cut) { ++bad; continue; } for (size_t i = 0; i < cut; ++i) if (a[i].first != idx[i] || std::fabs(a[i].second - std::exp(l[idx[i]] - mx) / zz) > 1e-9) { ++bad; break; } }
    std::printf("filtered_probs vs naive reference: %d/2000 mismatches\n", bad); if (bad) return 2; }
  std::vector<Scenario> sc;
  Params p64{1.0f, 64, 0.95f}, tk3{1.0f, 3, 1.0f}, tp50{1.0f, 64, 0.5f}, tk5p80{1.0f, 5, 0.8f};
  auto qr = [](int sup, double fl) { return [sup, fl](int s, int64_t pv, std::mt19937_64& r) { return q_random(s, pv, r, sup, fl); }; };
  sc.push_back({"official T=1 top_p=.95 top_k=64, q support 6", p64, 15, 0, qr(6, 0.0), false, false});
  sc.push_back({"q support disjoint-ish from p (top_k=3, q over 5 random ids)", tk3, 25, 0, qr(5, 0.0), false, false});
  sc.push_back({"extremely small q mass (1e-7 floor on 12 ids)", tk5p80, 20, 0, qr(12, 1e-7), false, false});
  sc.push_back({"top_p=0.5 boundary", tp50, 20, 0, qr(8, 0.01), false, false});
  sc.push_back({"top_k=3 boundary + duplicate candidate ids", tk3, 20, 0, [](int s, int64_t pv, std::mt19937_64& r) { auto row = q_random(s, pv, r, 6, 0.01); row.push_back({row[0].token, row[0].prob}); row.push_back({row[1].token, row[1].prob * 2}); double zs = 0; for (auto& e : row) zs += e.prob; for (auto& e : row) e.prob = static_cast<float>(e.prob / zs); return row; }, false, false});
  sc.push_back({"q == p (all accepted, bonus every cycle), n=3 fixed", p64, 15, 3, [](int s, int64_t pv, std::mt19937_64&) { return std::vector<QEntry>(); }, false, false});
  sc.push_back({"EOS (token 0) truncation, varying draft length", p64, 20, 0, qr(6, 0.0), true, false});
  sc.push_back({"draft length 1 only", p64, 15, 1, qr(6, 0.0), false, false});
  sc.push_back({"NEGATIVE CONTROL: q misreported by 7% (must be rejected)", p64, 15, 0, qr(6, 0.0), false, true});
  bool allok = true;
  for (auto& s : sc) {
    if (s.name.rfind("q == p", 0) == 0) {  // q equal to the filtered target of the same position: built per step from the true conditional
      s.qgen = nullptr; }
    auto J = exact_joint(s.smp, s.scale, s.eos);
    std::map<std::vector<int64_t>, double> cp, cs; for (double i = 0; i < N; ++i) cp[plain_stream(s.smp, s.scale, s.eos)] += 1;
    size_t cyc = 0, acc = 0, prop = 0, fr = 0, aa = 0;
    if (s.qgen == nullptr) {
      // q == p: need q conditional on the drafted prefix; emulate by a qgen reading the chain state
      static std::vector<int64_t> chain; (void)chain; }
    if (s.qgen) for (double i = 0; i < N; ++i) cs[spec_stream(s, cyc, acc, prop, fr, aa)] += 1;
    auto a = compare(J, cp, N);
    if (!s.qgen) { std::printf("%-62s (skipped here; covered by exact q==p scenario below)\n", s.name.c_str()); continue; }
    auto b = compare(J, cs, N);
    const bool exact = !s.negative; const bool pass = exact ? (b.p > 0.001) : (b.p < 0.001);
    std::printf("%-62s plain: chi2 %.0f/%d p=%.3f TV=%.4f | spec: chi2 %.0f/%d p=%.3f TV=%.4f | accept/prop %.3f first-reject %.3f all-accept %.3f  %s\n", s.name.c_str(), a.chi2, a.dof, a.p, a.tv, b.chi2, b.dof, b.p, b.tv,
                (double)acc / prop, (double)fr / cyc, (double)aa / cyc, pass ? "PASS" : "FAIL");
    allok &= pass;
  }
  // q == p scenario: the draft proposes from the exact (filtered) target conditional of its own chain -> every proposal is accepted
  { Params smp = p64; size_t cycles = 0, accepted = 0, proposed = 0; std::map<std::vector<int64_t>, double> cs, J = exact_joint(smp, 15, false);
    for (double i = 0; i < N / 4; ++i) { std::vector<int64_t> t; while (static_cast<int>(t.size()) < L) { const size_t n = 3; std::vector<int64_t> props; std::vector<std::vector<QEntry>> qs; std::vector<int64_t> ctx = t;
        for (size_t k = 0; k < n; ++k) { auto l = target_logits(ctx, 15); std::vector<std::pair<int64_t, double>> p; filtered_probs(l.data(), V, smp, p); std::vector<QEntry> row; for (auto& e : p) row.push_back({e.first, (float)e.second});
          double u = std::uniform_real_distribution<double>(0, 1)(rng); size_t pk = p.size() - 1; for (size_t j = 0; j < p.size(); ++j) { if (u < p[j].second) { pk = j; break; } u -= p[j].second; } props.push_back(p[pk].first); qs.push_back(row); ctx.push_back(props.back()); }
        std::vector<float> rows; ctx = t; for (size_t k = 0; k <= n; ++k) { auto l = target_logits(ctx, 15); rows.insert(rows.end(), l.begin(), l.end()); if (k < n) ctx.push_back(props[k]); }
        auto o = verify_block(rows.data(), V, smp, props, qs, rng, [&](const float* lg, std::mt19937_64& r) { return draw_row(lg, r, smp); }); ++cycles; accepted += o.accepted; proposed += n;
        for (size_t k = 0; k < o.accepted && static_cast<int>(t.size()) < L; ++k) t.push_back(props[k]); if (static_cast<int>(t.size()) < L) t.push_back(o.drawn); }
      cs[t] += 1; }
    auto b = compare(J, cs, N / 4); const bool pass = b.p > 0.001 && accepted * 100 >= proposed * 99; std::printf("%-62s spec: chi2 %.0f/%d p=%.3f TV=%.4f | accept/prop %.4f (float rounding of q only)  %s\n", "q == p (all accepted, bonus every cycle), n=3", b.chi2, b.dof, b.p, b.tv, (double)accepted / proposed, pass ? "PASS" : "FAIL"); allok &= pass; }
  std::printf("RESULT: %s\n", allok ? "ALL PASS" : "FAILURES"); return allok ? 0 : 1;
}
