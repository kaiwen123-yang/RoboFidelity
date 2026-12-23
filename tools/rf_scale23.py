"""Resolve the Warp crossover at the actual 24-policy width after exclusive Go2 training."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.rf_pool import check,read,write,sha,release
from tools.rf_report23 import GPU
from tools.rf_route22 import STATE,MASK

SIZES=(4096,8192,12288,16384,24576,32768)


def layout(text,warps):
    check(warps in (1,2,4),"warp count")
    for src,dst in [
        ("__shared__ World w;",f"__shared__ World sharedWorld[{warps}]; World& w=sharedWorld[threadIdx.x/32];"),
        ("int id=blockIdx.x, lane=threadIdx.x;",f"int id=blockIdx.x*{warps}+threadIdx.x/32, lane=threadIdx.x%32; if(id>=j.n)return;"),
        ("<<<n,32,0,",f"<<<(n+{warps-1})/{warps},{32*warps},0,")]:
        check(text.count(src)==1,"kernel drift")
        text=text.replace(src,dst)
    return text


def jobs():
    cases=[(n,w)for n in SIZES for w in (1,2,4)]
    for block,order in [(1,cases),(2,cases[::-1])]:
        for n,w in order:
            yield f"w{block}-{n}-{w}",dict(worlds=n,warps=w,block=block)


def compile_plan(root):
    check(not (root/"plan.json").exists(),"existing scale plan")
    libs={}
    kernel=ROOT/"robofidelity/warp23.cu"
    for w in (1,2,4):
        source=root/f"w{w}.cu"
        source.write_text(layout(kernel.read_text(),w))
        lib=root/f"w{w}.so"
        with (root/f"w{w}.build").open("w")as log:
            subprocess.run(["nvcc","-std=c++17","-O3","-arch=sm_120","--fmad=false","--shared",
                            "-Xcompiler=-fPIC","--cudart=shared","-Xptxas=-v","-I"+str(kernel.parent),
                            str(source),"-o",str(lib)],stdout=log,stderr=log,check=True)
        libs[lib.name]=sha(lib)
    rows=dict(jobs())
    tasks=[dict(id=k,stage="warp",asks=k,alone=True,lane="gpu",tries=1,done=f"receipts/{k}.json",
                ok=[["eligible","==",True]],run=["{bin}/py42","-B","-u","{repo}/tools/rf_scale23.py","run","{root}",k])
           for k in rows]
    pins=["tools/rf_scale23.py","tools/rf_warp23.py","tools/rf_route_mix22.py","tools/rf_route22.py",
          "tools/rf_report23.py","tools/rf_lanes.py","tools/rf_pool.py","robofidelity/warp23.cu",
          "robofidelity/go2_fast.cu","robofidelity/go2_fast.h","robofidelity/go2_fast_fill.h"]
    write(root/"plan.json",dict(schema="rf.lanes.v1",root=str(root),repo=str(ROOT),deadline=None,
        strict_edges=True,isolated_logs=True,gpu_after=["../long23/lanes-complete.json#plan","==",GPU],
        gpu_idle_mib=512,capacity=dict(cores=1,gpu=1,judge=1),env={"CODEX_HOOK":"0"},jobs=rows,tasks=tasks,
        names=dict(bin=str(root.parent/"next22/bin")),pins={k:sha(ROOT/k) for k in pins},libs=libs))
    write(root/"registration.json",dict(plan=sha(root/"plan.json"),after=GPU,source=sha(kernel),
          variants=libs,order=list(rows),fmad=False,primary="12288 late10_2",deadline=None))


def run(root,k):
    from tools.rf_warp23 import Pair,probe,masks,t
    base=root.parent
    release(base/"next22/device")
    p=read(root/"plan.json")
    check(sha(root/"plan.json")==read(root/"registration.json")["plan"] and
          sha(base/"long23/plan.json")==GPU==read(base/"long23/lanes-complete.json")["plan"],"handoff")
    job=p["jobs"][k]
    lib=root/f"w{job['warps']}.so"
    src=base/"next22/a/step-cpu.npz"
    history=base/"route22/inputs/s1-both.bin"
    check(sha(lib)==p["libs"][lib.name] and sha(src)==STATE and sha(history)==MASK,"pin")
    n=job["worlds"]
    t.set_num_threads(1)
    b=Pair(lib,src,n)
    active=t.from_numpy(masks(n,history.read_bytes())["late"]).cuda()
    fixed=lambda a:t.full((n,),a,dtype=t.int32,device="cuda")
    cases={"all10":fixed(10),"all2":fixed(2),"all1":fixed(1),
           "late10_2":t.where(active,fixed(10),fixed(2)),"late2_1":t.where(active,fixed(2),fixed(1))}
    order=["scalar","warp"] if job["block"]==1 else ["warp","scalar"]
    rows={name:probe(b,cases[name],order) for name in (cases if job["block"]==1 else reversed(cases))}
    write(root/f"receipts/{k}.json",dict(id=k,plan=sha(root/"plan.json"),job=job,rows=rows,
          eligible=all(v["eligible"] for v in rows.values()),scope="Paired isolated Go2 20 ms action only."))


if __name__=="__main__":
    op,path,*keys=sys.argv[1:]
    check(__debug__ and os.getenv("CODEX_HOOK")=="0","scope")
    ({"compile":compile_plan,"run":run}[op])(Path(path).resolve(),*keys)
