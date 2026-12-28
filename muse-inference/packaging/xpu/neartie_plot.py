import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
arms=["plain-flat","plain-ring","DFlash-flat","DFlash-ring"]; margin=[0.0046,0.0135,0.0201,0.0342]; pick=["24105","373","373","373"]
fig,ax=plt.subplots(1,2,figsize=(11,3.8))
c=["#c0504d","#1f77b4","#1f77b4","#1f77b4"]; ax[0].bar(arms,margin,color=c)
for i,(m,p) in enumerate(zip(margin,pick)): ax[0].text(i,m+0.001,f"picks {p}",ha="center",fontsize=8)
ax[0].set_ylabel("top-1 minus top-2 logit"); ax[0].set_title("Divergence row (32K prompt, pos 32,464): margin per arm",fontsize=9); ax[0].grid(alpha=.3,axis="y")
lab=["margin (4 arms)","contested-token diff\nbetween arms","flat-vs-ring max|dlogit|\n(mean over 11 rows)"]; lo=[0.0046,0.002,0.2291]; hi=[0.0342,0.0197,0.3034]
ax[1].barh(lab,[h-l for l,h in zip(lo,hi)],left=lo,color=["#1f77b4","#1f77b4","#999"]); ax[1].set_xscale("log"); ax[1].set_xlabel("logit units (log scale)")
ax[1].set_title("Margins sit an order of magnitude below the numerical noise",fontsize=9); ax[1].grid(alpha=.3)
plt.tight_layout()
for e in ("png","svg"): plt.savefig("docs/img/xe2_bline/near_tie_logit_margin.%s"%e,dpi=120)
fig,ax=plt.subplots(figsize=(7,3.6)); names=["rewind guard\n(3 over-margin rewinds)","compute-buffer release\n(3 injected-failure runs)","prefix_cache_entries 8\n(3 requests)"]
ax.bar([0,1,2],[3,3,3],color="#2ca02c",label="candidate: pass"); ax.bar([0],[3],color="#c0504d",width=.3,label="baseline w/o guard: accepted & corrupting (3/3)")
ax.set_xticks([0,1,2]); ax.set_xticklabels(names,fontsize=8); ax.set_ylabel("cases"); ax.set_title("Phase 7 regression: 0 implementation failures, 0 environment failures",fontsize=9); ax.legend(fontsize=7); plt.tight_layout()
for e in ("png","svg"): plt.savefig("docs/img/xe2_bline/phase7_regression_results.%s"%e,dpi=120)
