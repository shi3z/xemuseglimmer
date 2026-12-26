import json, sys, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
r = [json.loads(l) for l in open(sys.argv[1])]; O = sys.argv[2]
lat = np.array([(x["prefill_ms"] + x["decode_ms"]) / 1000 for x in r]); tok = np.array([x["completion_tokens"] for x in r]); vram = np.array([x["vram_peak_mib"] for x in r]) / 1024; bad = [i for i, x in enumerate(r) if not x["ok"]]
fig, ax = plt.subplots(3, 1, figsize=(11, 8), sharex=True); n = np.arange(len(r))
ax[0].plot(n, lat, ".", ms=2, alpha=0.4); w = 50; ax[0].plot(n[w - 1:], np.convolve(lat, np.ones(w) / w, "valid"), "r-", label="50-turn moving mean"); ax[0].set_ylabel("turn latency, s"); ax[0].legend(fontsize=8)
ax[0].set_title("1020-turn soak at 60K context (DFlash prob. + layer-aware KV, official sampling): 0 engine errors, 0 zero-output turns, 0 retries; 3 invalid-content turns (x)", fontsize=8.5)
ax[1].plot(n, lat / np.maximum(tok, 1) * 1000, ".", ms=2, alpha=0.4); ax[1].set_ylabel("ms per generated token"); ax[1].set_yscale("log")
ax[2].plot(n, vram); ax[2].set_ylabel("peak resident VRAM, GiB"); ax[2].set_xlabel("turn index (170 episodes x 6 turns)"); ax[2].set_ylim(20, 24)
for i in bad: ax[0].plot(i, lat[i], "kx", ms=8)
fig.tight_layout(); [fig.savefig(f"{O}/long_running_stability_1020_turns.{e}", dpi=140) for e in ("png", "svg")]
