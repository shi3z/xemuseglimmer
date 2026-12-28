import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
k=[("GEMM mul_mat (42 launches, incl. 1.9 ms vocab proj.)",5.87),("attention: flash tile (5) + MKL sgemm (18)",2.61),("bin_bcast elementwise (156)",0.66),("pad",0.30),("top_k",0.19),("quantize",0.16),("cpy",0.10),("rms_norm",0.06),("get_rows",0.05)]
fig,ax=plt.subplots(figsize=(10,4)); y=range(len(k)); ax.barh([a for a,_ in k][::-1],[b for _,b in k][::-1],color="#1f77b4")
for i,(a,b) in enumerate(k[::-1]): ax.text(b+0.05,i,f"{b:.2f} ms",va="center",fontsize=8)
ax.axvline(5.0,color="#c0504d",ls="--"); ax.text(5.1,0.2,"weight-read floor\n2.3 GB / 456 GB/s = 5.0 ms (GEMM 5.87)",color="#c0504d",fontsize=7.5)
ax.set_xlabel("device time per draft call (ms)"); ax.set_title("Draft Latency Breakdown: 10.2 ms busy of 10.8 ms span, 442 kernels",fontsize=9); ax.set_xlim(0,8.5); ax.grid(alpha=.3,axis="x"); plt.tight_layout()
for e in ("png","svg"): plt.savefig("docs/img/xe2_bline/draft_latency_kernel_breakdown.%s"%e,dpi=120)
