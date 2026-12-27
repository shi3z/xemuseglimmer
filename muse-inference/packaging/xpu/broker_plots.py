import json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
rows=[json.loads(l) for l in open("docs/data/xe2_kv_sharing_broker/broker.jsonl")]
def pick(mode,sh=8000):
    d={}
    for r in rows:
        if r["mode"]==mode and r["shared_tokens"]==sh: d[r["agents"]]=r
    return [d[k] for k in sorted(d)]
sf,nv,ind=pick("single_flight"),pick("naive"),pick("independent")
fig,ax=plt.subplots(1,3,figsize=(13,3.8))
for a,key,t,yl in ((ax[0],"wall_s","Total completion time (8K shared + 0.5K unique per agent)","seconds"),(ax[1],"ttft_p95","TTFT p95 (cold burst, includes queueing)","seconds"),(ax[2],"total_prefilled_tokens","Prefilled tokens (GPU prefill work)","tokens")):
    a.plot([r["agents"] for r in nv],[r[key] for r in nv],"o-",color="#c0504d",label="shared prefix cache, no broker (burst)")
    a.plot([r["agents"] for r in sf],[r[key] for r in sf],"s-",color="#1f77b4",label="PrefixBroker (single-flight)")
    a.plot([r["agents"] for r in ind],[r[key] for r in ind],"^",color="#555",label="independent sessions",ms=9)
    a.set_xscale("log",base=2); a.set_xlabel("agents"); a.set_ylabel(yl); a.set_title(t,fontsize=9); a.grid(alpha=.3)
ax[0].legend(fontsize=7)
plt.suptitle("Multi-agent KV sharing: cold burst of N agents on one B60 (16/32 agents: max 8 admitted at once)",fontsize=10); plt.tight_layout()
for e in ("png","svg"): plt.savefig(f"docs/img/xe2_bline/multi_agent_throughput_scaling_broker.{e}",dpi=130)
fig,ax=plt.subplots(figsize=(6,3.8))
ax.plot([r["agents"] for r in sf],[r["peak_vram_gib"] for r in sf],"s-",label="PrefixBroker"); ax.plot([r["agents"] for r in nv],[r["peak_vram_gib"] for r in nv],"o-",color="#c0504d",label="no broker")
ax.set_xscale("log",base=2); ax.set_xlabel("agents"); ax.set_ylabel("peak VRAM (GiB)"); ax.set_title("Multi-agent KV memory scaling (8K shared prefix)",fontsize=10); ax.legend(); ax.grid(alpha=.3); plt.tight_layout()
for e in ("png","svg"): plt.savefig(f"docs/img/xe2_bline/multi_agent_kv_memory_scaling_broker.{e}",dpi=130)
