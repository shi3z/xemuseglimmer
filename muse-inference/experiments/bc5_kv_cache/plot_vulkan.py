import csv
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
rows = [r for r in csv.reader(open("results/vulkan_bench_dev0.csv")) if r and not r[0].startswith("#")]; h = rows[0]; rows = [dict(zip(h, r)) for r in rows[1:]]
col = {"fp16_load": "#888", "int4_sw": "#1f77b4", "bc5_sw": "#2ca02c", "bc5_hw_tex(texelFetch x16)": "#d62728", "bc5_hw_gather(x8)": "#ff7f0e"}
fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
for a, pat in zip(ax, ("contiguous", "random_block")):
    for m, c in col.items():
        p = sorted([(int(r["fp16_equiv_mib"]), float(r["median_ms"])) for r in rows if r["mode"] == m and r["pattern"] == pat]); a.plot([x[0] for x in p], [x[1] for x in p], "o-", color=c, label=m, ms=4)
    a.set_xscale("log", base=2); a.set_yscale("log"); a.set_title(pat); a.set_xlabel("KV values held (MiB as FP16)"); a.grid(alpha=.3, which="both")
ax[0].set_ylabel("time per full pass (ms, median)"); ax[0].legend(fontsize=7)
fig.suptitle("Intel Arc Pro B60 (Xe2), Vulkan compute: reading + expanding the SAME number of KV values (lower is better). <=4 MiB points are launch-bound")
fig.tight_layout(); fig.savefig("figs/vulkan_bc5_decode_time.png", dpi=140); fig.savefig("figs/vulkan_bc5_decode_time.svg")
