// Targeted rewind-guard test: a rewind further back than the window margin on a layer-aware cache must be REFUSED (else the sliding layers attend to a truncated window).
// PASS (candidate): rewind refused and no violation. FAIL (baseline without the guard): rewind accepted and the next step attends to a wrong set.
#define main kv_main
#include "kv_random_test.cpp"
#undef main
int main() {
  Cfg g{60, 8, 20000, 1, 0}; Sim R(g, true); std::mt19937_64 rng(5);
  auto sq = R.c.seq_new(); int id = *sq; int bad_accept = 0, refused = 0, viol0;
  auto feed = [&](int from, int to) { for (int a = from; a < to; a += 8) { int b = std::min(to, a + 8); std::vector<int> ids(b - a, id), ps; std::vector<uint32_t> tk; for (int q = a; q < b; ++q) { ps.push_back(q); tk.push_back((uint32_t)(rng() & 0xffff)); } if (!step(R, ids, ps, tk)) return false; } return true; };
  if (!feed(0, 160)) { std::puts("setup refused"); return 2; }
  for (int target : {150, 140, 100, 60, 30}) {   // margin is 12, window 24: only targets within ~margin of the head are legal
    viol0 = n_viol; bool ok = R.c.rewind(id, target);
    if (ok) { // continue from the rewound position and check what the sliding layers attend to
      R.toks[id].resize(target); bool s = feed(target, target + 8); (void)s; if (n_viol > viol0) ++bad_accept; } else ++refused;
    // re-establish a long sequence for the next target
    R.c.seq_rm(id); R.toks.erase(id); auto n2 = R.c.seq_new(); id = *n2; if (!feed(0, 160)) { std::puts("setup2 refused"); return 2; }
  }
  std::printf("rewinds refused %d, accepted-but-corrupting %d, total violations %ld\n", refused, bad_accept, n_viol); return bad_accept ? 1 : 0;
}
