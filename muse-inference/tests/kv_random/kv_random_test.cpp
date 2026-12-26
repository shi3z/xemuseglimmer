// Randomised property test of CellCache (flat layout vs windowed slot table). Replays the same logical operations
// (prefill chunks, decode, speculative commit/rollback via rewind, checkpoint clone with upto, restore, fork, seq_rm,
// ring wraparound by running far past the window) on a flat cache F and a layer-aware cache R, and checks after every
// placed step: for every token and for both layer kinds (global, sliding window W) the set of attended (cell -> payload)
// pairs equals the independent expectation, i.e. the logical positions [max(0,p-W+1),p] (sliding) / [0,p] (global) with the
// content tag of THIS sequence's token history. A payload shadow array per layer kind plays the role of the K/V bytes, so a
// physical row reused while an old reference remained shows up as a wrong tag. Not tested here: the byte layer itself.
#define protected public
#define private public
#include <executorch/extension/llm/cache/cell_cache.h>
#undef protected
#undef private
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <set>
using namespace executorch::extension::llm::cache;
static int W = 24, MARGIN = 12;
struct Cfg { int slots; int chunk; int cap; uint64_t seed; int ops; };
static uint64_t H(uint64_t a, uint64_t b) { uint64_t x = a * 0x9E3779B97F4A7C15ull ^ (b + 0x7F4A7C15ull + (a << 6) + (a >> 2)); x ^= x >> 29; x *= 0xBF58476D1CE4E5B9ull; x ^= x >> 32; return x | 1; }
struct Sim {
  CellCache c; bool windowed; std::vector<uint64_t> gpay, wpay; std::map<int, std::vector<uint32_t>> toks; // seq -> token history
  Sim(const Cfg& g, bool win) : c(CacheGeometry{{LayerGeometry{LayerPolicy{LayerPolicy::Kind::Flat, 0}, 2, 8}, LayerGeometry{LayerPolicy{LayerPolicy::Kind::Ring, W}, 2, 8}}}, CacheConfig{g.cap, 0}), windowed(win), gpay(g.cap, 0), wpay(win ? g.slots : 0, 0) {
    if (win && !c.enable_window_table(g.slots, MARGIN)) { std::fprintf(stderr, "enable_window_table failed\n"); std::exit(2); } }
};
#include <string>
#include <vector>
static std::map<int, std::vector<std::string>> oplog;
static void lg(int id, const std::string& m) { oplog[id].push_back(m); if (oplog[id].size() > 12) oplog[id].erase(oplog[id].begin()); }
static long n_checks = 0, n_viol = 0, n_refused_step = 0, n_refused_clone = 0, n_ops[16] = {0};
static void viol(const char* m, int seq, int pos, long a = 0, long b = 0) { ++n_viol; if (n_viol < 4) { std::fprintf(stderr, "VIOLATION %s seq %d pos %d (%ld,%ld)\n  last ops of seq:", m, seq, pos, a, b); for (auto& x : oplog[seq]) std::fprintf(stderr, " | %s", x.c_str()); std::fprintf(stderr, "\n"); } }
// place one step (ids/positions/tokens), write payload tags, verify masks. returns false if the cache refused.
static bool step(Sim& s, const std::vector<int>& ids, const std::vector<int>& pos, const std::vector<uint32_t>& tok) {
  if (!s.c.declare_step(std::vector<int32_t>(ids.begin(), ids.end()))) return false;
  std::vector<int32_t> p(pos.begin(), pos.end());
  const CellStep* g = s.c.place_step(0, p.data(), (int)p.size());
  if (!g) { s.c.abandon_step(); return false; }
  const CellStep* w = s.c.place_step(1, p.data(), (int)p.size());
  if (!w) { viol("ring step null", ids[0], pos[0]); return false; }
  for (size_t i = 0; i < ids.size(); ++i) {
    s.toks[ids[i]].resize(std::max<size_t>(s.toks[ids[i]].size(), pos[i] + 1)); s.toks[ids[i]][pos[i]] = tok[i];
    s.gpay[g->cells[i]] = H(tok[i], pos[i] * 1000003ull + ids[i] * 0 + 7);
    if (s.windowed) s.wpay[w->cells[i]] = H(tok[i], pos[i] * 1000003ull + 7); else s.gpay[w->cells[i]] = s.gpay[w->cells[i]];
  }
  for (size_t i = 0; i < ids.size(); ++i) for (int kind = 0; kind < 2; ++kind) {
    const CellStep* st = kind == 0 ? g : w; const auto& pay = (kind == 1 && s.windowed) ? s.wpay : s.gpay; const int win = kind == 0 ? 0 : W; ++n_checks;
    std::set<int> got; 
    for (int j = 0; j < st->read_len; ++j) if (st->mask_bits[i * st->read_len + j]) {
      // decode which logical position this cell carries: search the sequence history for the tag
      const auto& th = s.toks[ids[i]]; int found = -1;
      for (int q = 0; q <= pos[i] && q < (int)th.size(); ++q) if (pay[j] == H(th[q], q * 1000003ull + 7)) { found = q; break; }
      if (found < 0) { viol("attended cell holds foreign/stale payload", ids[i], pos[i], j, kind); continue; }
      if (!got.insert(found).second) viol("position attended twice", ids[i], pos[i], found, kind);
    }
    const int lo = win > 0 ? std::max(0, pos[i] - win + 1) : 0; std::set<int> want; for (int q = lo; q <= pos[i]; ++q) want.insert(q);
    // positions of the same chunk after i are not attended (causal); earlier ones of this step are
    if (got != want && n_viol < 3) { std::fprintf(stderr, "  missing:"); for (int q : want) if (!got.count(q)) std::fprintf(stderr, " %d", q); std::fprintf(stderr, " extra:"); for (int q : got) if (!want.count(q)) std::fprintf(stderr, " %d", q); std::fprintf(stderr, " step len %zu kind %d\n", ids.size(), kind); }
    if (got != want) viol(kind ? "sliding attended set != window" : "global attended set != prefix", ids[i], pos[i], got.size(), want.size());
  }
  s.c.end_step(); return true;
}

static void invariant(Sim& s, const char* what, long op) {
  if (!s.windowed) return;
  for (int id = 0; id < 64; ++id) {
    if (!(s.c.reserved_ & (1ull << id)) || !(s.c.winvalid_ & (1ull << id)) || s.c.info_[id].count == 0) continue;
    int top = s.c.pos(id), lo = std::max(0, top - W + 1); std::set<int> have;
    for (int j = 0; j < s.c.wused_end_; ++j) if ((s.c.wowners_[j] & (1ull << id)) && s.c.wpos_[j] >= lo && s.c.wpos_[j] < top) have.insert(s.c.wpos_[j]);
    if ((int)have.size() != top - lo) { static int pr = 0; if (pr++ < 3) { std::fprintf(stderr, "INVARIANT broken after op %ld (%s): seq %d pos %d holds %zu of %d window rows; max_pos %d; missing:", op, what, id, top, have.size(), top - lo, s.c.info_[id].max_pos); for (int q = lo; q < top; ++q) if (!have.count(q)) std::fprintf(stderr, " %d", q); std::fprintf(stderr, "\n"); } ++n_viol; }
  }
}
int main(int argc, char** argv) {
  if (getenv("KV_TEST_MARGIN")) MARGIN = atoi(getenv("KV_TEST_MARGIN"));
  Cfg g{argc > 1 ? atoi(argv[1]) : 200, argc > 2 ? atoi(argv[2]) : 16, 20000, argc > 3 ? (uint64_t)atoll(argv[3]) : 1, argc > 4 ? atoi(argv[4]) : 3000};
  Sim F(g, false), R(g, true); std::mt19937_64 rng(g.seed); std::map<int, int> role; // seq id -> 1 live, 2 checkpoint (same ids in both)
  auto rnd = [&](int n) { return (int)(rng() % n); }; long ops_done = 0, restore_ok = 0, reprefill = 0, live_refused_fit = 0;
  auto feed = [&](int id, int from, int to) -> bool { // chunked prefill of tokens [from,to) with pseudo tokens; on both caches
    for (int a = from; a < to; a += g.chunk) { int b = std::min(to, a + g.chunk); std::vector<int> ids(b - a, id), ps; std::vector<uint32_t> tk; for (int q = a; q < b; ++q) { ps.push_back(q); tk.push_back((uint32_t)(rng() & 0xffff)); }
      bool okf = step(F, ids, ps, tk), okr = step(R, ids, ps, tk); if (okf != okr) { if (okf && !okr) ++n_refused_step; if (!okf) viol("flat refused", id, a); return false; } if (!okr) return false; }
    return true; };
  auto drop = [&](int id) { F.c.seq_rm(id); R.c.seq_rm(id); F.toks.erase(id); R.toks.erase(id); role.erase(id); };
  auto live_need = [&]() { int n = 0; for (auto& [id, r] : role) if (r == 1) ++n; return n; };
  for (long op = 0; op < g.ops; ++op, ++ops_done) {
    invariant(R, "before op", op);
    int kind = rnd(100); std::vector<int> lives, cks; for (auto& [id, r] : role) (r == 1 ? lives : cks).push_back(id);
    if (kind < 12 || lives.empty()) { // new sequence with a prefill of random length (some far past the window: wraparound)
      if (live_need() >= 3) { drop(lives[rnd(lives.size())]); continue; }
      auto a = F.c.seq_new(), b = R.c.seq_new(); if (!a || !b || *a != *b) { viol("seq_new mismatch", -1, -1); break; }
      int id = *a; int len = 1 + rnd(4 * W + 40); oplog[id].clear(); lg(id, "new len " + std::to_string(len)); F.toks[id]; R.toks[id]; role[id] = 1; ++n_ops[0];
      if (!feed(id, 0, len)) { drop(id); }
    } else if (kind < 45) { // decode 1..3 tokens one at a time (batched across live seqs sometimes)
      int id = lives[rnd(lives.size())]; int n = 1 + rnd(3); ++n_ops[1]; lg(id, "decode " + std::to_string(n) + " at " + std::to_string(F.c.pos(id)));
      for (int k = 0; k < n; ++k) { int p = F.c.pos(id); if (p != R.c.pos(id)) { viol("pos mismatch", id, p); break; } if (!feed(id, p, p + 1)) { ++live_refused_fit; if (!(R.c.winvalid_ & (1ull << id))) { ++n_ops[8]; drop(id); break; } if (live_need() * (W + MARGIN + g.chunk) + 2 * (W + MARGIN) < g.slots) viol("live step refused although slots fit", id, p); drop(id); break; } }
    } else if (kind < 60) { // speculative: verify block of k draft tokens, accept m<k, rollback the rest via rewind
      int id = lives[rnd(lives.size())]; int k = 2 + rnd(8), p = F.c.pos(id); ++n_ops[2];
      if (!feed(id, p, p + k)) { drop(id); continue; }
      int keep = p + rnd(k + 1); lg(id, "spec p=" + std::to_string(p) + " k=" + std::to_string(k) + " keep=" + std::to_string(keep)); F.c.rewind(id, keep); if (!R.c.rewind(id, keep)) { ++n_ops[7]; drop(id); continue; } F.toks[id].resize(keep); R.toks[id].resize(keep);
      if (F.c.pos(id) != R.c.pos(id) || F.c.pos(id) != keep) viol("rewind pos", id, keep);
    } else if (kind < 72) { // checkpoint: clone with upto <= pos
      int id = lives[rnd(lives.size())]; int pos = F.c.pos(id); if (pos == 0) continue; int upto = rnd(3) == 0 ? 1 + rnd(pos) : pos; ++n_ops[3];
      if (cks.size() >= 3) drop(cks[rnd(cks.size())]);
      auto fa = F.c.seq_clone(id, upto); auto ra = R.c.seq_clone(id, upto);
      if (fa && !ra) { ++n_refused_clone; F.c.seq_rm(*fa); }
      else if (fa && ra) { if (*fa != *ra) viol("clone id mismatch", id, upto); F.toks[*fa] = F.toks[id]; F.toks[*fa].resize(upto); R.toks[*ra] = R.toks[id]; R.toks[*ra].resize(upto); role[*fa] = 2; }
      else if (!fa) { viol("flat clone refused", id, upto); }
    } else if (kind < 88 && !cks.empty()) { // restore / fork from a checkpoint (maybe a shorter prefix), then continue
      int ck = cks[rnd(cks.size())]; int pos = F.c.pos(ck); if (pos == 0) continue; int upto = rnd(2) ? pos : 1 + rnd(pos); ++n_ops[4];
      if (live_need() >= 3) { drop(lives[rnd(lives.size())]); continue; }
      auto fa = F.c.seq_clone(ck, upto), ra = R.c.seq_clone(ck, upto);
      if (fa && ra) { ++restore_ok; oplog[*fa].clear(); lg(*fa, "restore from ck " + std::to_string(ck) + " upto " + std::to_string(upto) + " (ck pos " + std::to_string(pos) + ")"); F.toks[*fa] = F.toks[ck]; F.toks[*fa].resize(upto); R.toks[*ra] = R.toks[ck]; R.toks[*ra].resize(upto); role[*fa] = 1; int ext = 1 + rnd(2 * W); if (!feed(*fa, upto, upto + ext)) drop(*fa); }
      else if (fa && !ra) { ++n_refused_clone; F.c.seq_rm(*fa); ++reprefill; // engine re-prefills: fresh seq with the same tokens
        auto a = F.c.seq_new(), b = R.c.seq_new(); int id = *a; if (*a != *b) { viol("seq_new mismatch", id, 0); break; } F.toks[id]; R.toks[id]; role[id] = 1;
        auto hist = F.toks[ck]; bool okp = true; for (int a0 = 0; a0 < upto && okp; a0 += g.chunk) { int b0 = std::min(upto, a0 + g.chunk); std::vector<int> ids(b0 - a0, id), ps; std::vector<uint32_t> tk; for (int q = a0; q < b0; ++q) { ps.push_back(q); tk.push_back(hist[q]); } okp = step(F, ids, ps, tk) && step(R, ids, ps, tk); }
        if (!okp) drop(id); }
      else if (!fa) viol("flat restore refused", ck, upto);
    } else if (kind < 94 && !lives.empty()) { drop(lives[rnd(lives.size())]); ++n_ops[5]; }
    else if (!cks.empty()) { drop(cks[rnd(cks.size())]); ++n_ops[6]; }
  }
  std::printf("slots %d chunk %d seed %llu ops %ld: checks %ld violations %ld | steps refused(R only) %ld clone refused %ld re-prefills %ld restores ok %ld live refused %ld | peak window rows %d/%d\n", g.slots, g.chunk, (unsigned long long)g.seed, ops_done, n_checks, n_viol, n_refused_step, n_refused_clone, reprefill, restore_ok, live_refused_fit, R.c.peak_window_used(), g.slots);
  return n_viol ? 1 : 0;
}
