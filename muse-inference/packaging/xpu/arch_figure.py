import sys, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
O = sys.argv[1]; fig, ax = plt.subplots(figsize=(11, 6.2)); ax.axis("off"); ax.set_xlim(0, 11); ax.set_ylim(0, 6.2)
def box(x, y, w, h, t, c="#dbe9f6", fs=8.5): ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03", fc=c, ec="#456", lw=1)); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs)
def arr(a, b): ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="->", color="#456"))
box(0.2, 4.9, 2.4, 1.0, "Agent harness / driver\n(closed-loop tasks, multi-agent\nstrategies; JSONL protocol)", "#fde9c9")
box(3.2, 4.9, 2.6, 1.0, "Batching worker / runner\nsessions, prefix cache (LRU),\ncontinuous batching (<=8 decode seqs)", "#dbe9f6")
box(6.4, 4.9, 2.2, 1.0, "Speculative executor\nprob. DFlash draft (n=7)\n+ target verify", "#dbe9f6")
box(9.0, 4.9, 1.8, 1.0, "Official sampling\nT=1.0 top-p .95\ntop-k 64", "#e6f3dc")
for a, b in (((2.6, 5.4), (3.2, 5.4)), ((5.8, 5.4), (6.4, 5.4)), ((8.6, 5.4), (9.0, 5.4))): arr(a, b)
box(0.2, 2.9, 5.2, 1.5, "KV cache (CellCache, per-token cells)\n13 global layers: shared across sessions by owner bit (13 KiB/row)\n39 sliding layers: window table, 12288 slots (39 KiB/slot), margin 128\nflat KV = 52 KiB/row   |   clone / rewind guard / LRU window victim", "#e6f3dc")
box(5.9, 2.9, 4.9, 1.5, "ggml-SYCL executor (OOM ladder)\nstaged K/V growth, graduated headroom,\ncompute-buffer release + re-reserve,\ncheckpoint eviction, host copy restore", "#f9d9d9")
arr((3, 4.9), (3, 4.4)); arr((7.5, 4.9), (7.5, 4.4)); arr((5.4, 3.65), (5.9, 3.65))
box(0.2, 0.7, 10.6, 1.6, "Intel Arc Pro B60 (Xe2 / Battlemage, 24 GB). Muse-Glimmer-1.5-30B Q4_K (52 layers). XMX/DPAS GEMMs, oneMKL FA, ESIMD.\nMeasured: prefill ~560 tok/s | plain decode ~16-24 tok/s | prob. DFlash 44-47 tok/s in agent loops | 128K context fits at 22.9 GiB peak\nverify 62 / 82 / 106 ms and draft 14.5 / 15.0 / 15.2 ms per cycle at 8K / 60K / 128K", "#eeeeee")
arr((3, 2.9), (3, 2.3)); arr((8.3, 2.9), (8.3, 2.3))
ax.text(5.5, 0.25, "Main branch is the stable build; all work above lives on experimental branches (current: experimental-bline-port)", ha="center", fontsize=8, style="italic")
fig.tight_layout(); [fig.savefig(f"{O}/system_overview.{e}", dpi=140) for e in ("png", "svg")]
