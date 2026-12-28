import csv
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
r = list(csv.DictReader(open("results/phase1c_layerwise.csv"))); L = sorted({int(x["layer"]) for x in r})
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
for lay, c in (("token", "#2ca02c"), ("channel", "#d62728"), ("mixed", "#ff7f0e")):
    for a, key, t in ((ax[0], "nrmse_K", "K nRMSE"), (ax[1], "nrmse_V", "V nRMSE")):
        a.plot(L, [float(x[key]) for x in r if x["method"] == "bc5s_scale64" and x["layout"] == lay], "o-", ms=3, color=c, label=lay); a.set_title(f"BC5 SNORM+scale64: {t} per layer"); a.set_yscale("log"); a.set_xlabel("layer"); a.grid(alpha=.3)
ax[0].legend()
ko = {int(x["layer"]): float(x["K_outlier_ratio"]) for x in r}; vo = {int(x["layer"]): float(x["V_outlier_ratio"]) for x in r}
ax[2].plot(L, [ko[l] for l in L], "s-", color="#444", label="K"); ax[2].plot(L, [vo[l] for l in L], "s-", color="#17becf", label="V"); ax[2].set_title("channel-outlier ratio (max / median channel RMS)"); ax[2].set_xlabel("layer"); ax[2].legend(); ax[2].grid(alpha=.3)
fig.tight_layout(); fig.savefig("figs/phase1c_layerwise_KV.png", dpi=140); fig.savefig("figs/phase1c_layerwise_KV.svg")
rows = list(csv.DictReader(open("results/phase1c_kvsplit.csv"))); rows = [x for x in rows if x["config"] != "none"]
fig, ax = plt.subplots(figsize=(11, 4.6)); lab = [x["config"].replace(" ", "\n", 1) for x in rows]
ax.bar(range(len(rows)), [float(x["kl_mean"]) for x in rows], color=["#d62728" if x["config"].endswith("K-only") else "#1f77b4" for x in rows]); ax.set_yscale("log")
ax.set_xticks(range(len(rows))); ax.set_xticklabels(lab, fontsize=5.5, rotation=70, ha="right"); ax.set_ylabel("logits KL (log scale)"); ax.set_title("K-only (red) vs V-only (blue) quantisation, 3x1024 tokens"); ax.grid(axis="y", alpha=.3)
fig.tight_layout(); fig.savefig("figs/phase1c_kvsplit_KL.png", dpi=140); fig.savefig("figs/phase1c_kvsplit_KL.svg")
