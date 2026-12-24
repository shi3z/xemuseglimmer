import glob,re,subprocess,sys,time,os
def vram(pid):
    tot,seen=0,set()
    for f in glob.glob(f"/proc/{pid}/fdinfo/*"):
        try:t=open(f).read()
        except OSError:continue
        m=re.search(r"drm-client-id:\s*(\d+)",t)
        if not m or m[1] in seen:continue
        seen.add(m[1])
        for mm in re.finditer(r"drm-total-vram\d*:\s*(\d+)\s*(\w+)",t): tot+=int(mm[1])*{"KiB":1024,"MiB":1<<20,"GiB":1<<30}.get(mm[2],1)
    return tot
R="b7/examples/models/muse-glimmer-batching/muse_glimmer_batching_runner";BD="b7/executorch/backends/native/runtime/engine/ggml/ggml/backends"
T="/home/shi3z/xemuseglimmer/muse-inference/tokenizers/glimmer_1_5/tokenizer.json"
def run(label,flags,mst,dflash=False):
    env=dict(os.environ,MUSE_WARMUP="1",MUSE_MAX_STEP_TOKENS="2048",PROMPT_FILE="r3/pc/A.txt",MUSE_PROMPT_LIST="r3/pc/h50.txt:r3/pc/h90.txt:r3/pc/h99.txt:r3/pc/add.txt:r3/pc/new.txt:r3/pc/A2.txt")
    cmd=[R,"-backend","native","-backend_dir",BD,"-pte","model/native-int4/model.ptn","-tokenizer",T,"-native_device","sycl:1","-max_session_tokens",str(mst),"-max_sessions","8","-max_new_tokens","1","-temperature","0","-prompt","x"]+flags
    if dflash: cmd+=["-dflash","-dflash_draft","model/native-int4/dflash2.ptn"]
    p=subprocess.Popen(cmd,env=env,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,text=True)
    pk=0
    import threading; out=[]; th=threading.Thread(target=lambda:out.append(p.stderr.read())); th.start()
    while p.poll() is None: pk=max(pk,vram(p.pid)); time.sleep(.05)
    th.join(); ok=len(re.findall(r"\[list \d",out[0]))
    print(f"{label}: peak VRAM {pk/2**30:.2f} GiB, requests completed {ok+1}/7",flush=True)
run("cache off, ctx 8192",[],8192)
run("cache on every x4, ctx 8192",["-prefix_cache_entries","4","-prefix_checkpoint_prompt_end","every","-prefix_capture_slots","4"],8192)
run("cache on every x4 + DFlash, ctx 8192",["-prefix_cache_entries","4","-prefix_checkpoint_prompt_end","every","-prefix_capture_slots","4"],8192,True)
run("cache on every x4, ctx 32768",["-prefix_cache_entries","4","-prefix_checkpoint_prompt_end","every","-prefix_capture_slots","4"],32768)
run("cache off, ctx 32768",[],32768)
