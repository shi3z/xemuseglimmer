import json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, statistics as st
fig,ax=plt.subplots(1,2,figsize=(12,3.8))
for n,c,l in (("soak96","#1f77b4","96K"),("soak128","#d62728","128K")):
    rows=[json.loads(x) for x in open(f"docs/data/xe2_soak_96k_128k/{n}.jsonl")]
    lat=[(r["prefill_ms"]+r["decode_ms"])/1000 for r in rows]
    ax[0].plot(range(len(lat)),lat,".",ms=2,color=c,alpha=.35,label=f"{l} turn latency")
    med=[st.median(lat[max(0,i-50):i+50]) for i in range(len(lat))]; ax[0].plot(med,"-",color=c,lw=2,label=f"{l} rolling median")
    ax[1].plot(range(len(rows)),[r["vram_peak_mib"]/1024 for r in rows],"-",color=c,label=f"{l} peak VRAM")
ax[0].set_xlabel("turn"); ax[0].set_ylabel("seconds"); ax[0].set_title("128K Long-running Stability: 1020 turns each, 0 errors",fontsize=10); ax[0].legend(fontsize=7); ax[0].grid(alpha=.3)
ax[1].set_xlabel("turn"); ax[1].set_ylabel("GiB"); ax[1].set_ylim(0,26); ax[1].set_title("Peak VRAM (flat)",fontsize=10); ax[1].legend(fontsize=7); ax[1].grid(alpha=.3)
plt.tight_layout()
for e in ("png","svg"): plt.savefig(f"docs/img/xe2_bline/long_running_stability_96k_128k.{e}",dpi=130)
