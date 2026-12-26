"""Go2 contact specialization. Dispatch high requests to one Warp each and low to one thread each."""
from pathlib import Path
import statistics
import subprocess
import time

from tools.rf_pool import check,read,sha
from tools.rf_route22 import STATE,MASK

ROOT=Path(__file__).resolve().parents[1]
MODES=("scalar","warp","indexed","serial","overlap","low_first")


def translation():
    # Protect old source bytes. The mapped kernel replaces only the world-ID lookup.
    code=ROOT/"robofidelity"
    warp=(code/"warp23.cu").read_text()
    route=(code/"route22.cu").read_text()
    inc='#include "go2_fast.cu"'
    check(warp.count(inc)==route.count(inc)==1,"common translation unit")
    header="__global__ void warp_action(const Model<R>* m,Job j) {"
    stop='\n}\n}\n\nextern "C" int rf_warp23'
    check(warp.count(header)==warp.count(stop)==1,"unrecognized cooperative kernel")
    body=warp[warp.index(header):warp.index(stop)+2]
    mapped=body.replace(header,"__global__ void mapped26(const Model<R>* m,Job j,const int* order) {")
    check(mapped.count("id=blockIdx.x,")==1,"unexpected world index")
    mapped=mapped.replace("id=blockIdx.x,","id=order[blockIdx.x],")
    return "\n".join([warp,route.replace(inc,""),"namespace cooperative {",mapped,"}",
                       (code/"hybrid26.cu").read_text()])


def build(root,folder,arch):
    check(arch in ("sm_89","sm_120"),"unsupported development architecture")
    src=folder/"generated.cu"
    src.write_text(translation())
    lib=folder/"paired.so"
    log=folder/"compile.txt"
    cmd=["nvcc","-std=c++17","-O3","-arch="+arch,"--fmad=false","--shared","-Xcompiler=-fPIC",
         "--cudart=shared","-Xptxas=-v","-I"+str(ROOT/"robofidelity"),str(src),"-o",str(lib)]
    with log.open("xb") as f:
        subprocess.run(cmd,stdout=f,stderr=f,check=True)
    return dict(eligible=True,source=sha(src),binary=sha(lib),build=sha(log),
                nvcc=subprocess.check_output(["nvcc","--version"],text=True),
                flags=cmd[1:-4],arch=arch)


def run(root,job):
    import numpy as np
    import torch as t
    from tools.rf_route_mix22 import pointers,stream,signature,difference,permute,masks
    from tools.rf_warp23 import Pair
    t.set_num_threads(1)
    lib=root/"runs/build/paired.so"
    check(sha(lib)==read(root/"receipts/build.json")["binary"],"CUDA library changed")
    src=root.parent/"next22/a/step-cpu.npz"
    history=root.parent/"route22/inputs/s1-both.bin"
    check(sha(src)==STATE and sha(history)==MASK,"action inputs")
    n,hi,lo=job["worlds"],job["high"],job["low"]
    b=Pair(lib,src,n)
    h,l=[t.full((n,),v,dtype=t.int32,device="cuda") for v in (hi,lo)]
    fine,coarse=[b.measure("scalar",v) for v in (h,l)]
    side=t.cuda.Stream()
    main=t.cuda.current_stream()
    def call(mode,sub,timed=False):
        for dest,init in zip(b.x,b.orig,strict=True):
            dest.copy_(init)
        if timed:
            t.cuda.synchronize()
            tic=time.perf_counter()
        if mode in ("scalar","warp"):
            b.cooperative=mode=="warp"
            b.launch(sub,b.x,b.out)
        else:
            check(not b.lib.rf_partition(n,*pointers([sub]),hi,*pointers([b.order,b.bad]),stream()),
                  "partition error")
            def part(p):
                code=b.lib.rf_hybrid26(b.model,n,*pointers([b.order,sub,*b.x,*b.out]),p,stream())
                check(not code,"kernel launch "+str(code))
            if mode=="indexed":
                b.cooperative=False
                b.launch(sub,b.x,b.out,True)
            elif mode=="serial":
                part(0)
                part(1)
            else:
                check(mode in ("overlap","low_first"),"mode")
                first=int(mode=="low_first")
                side.wait_stream(main)
                with t.cuda.stream(side):
                    part(first)
                part(1-first)
                main.wait_stream(side)
        t.cuda.synchronize()
        if timed:
            return 1000*(time.perf_counter()-tic)
        return [x.clone() for x in b.x[:3]+b.out]

    order=MODES if job["block"]==1 else MODES[::-1]
    layouts=masks(n,history.read_bytes())
    rows={}
    for key in (layouts if job["block"]==1 else reversed(layouts)):
        mask=layouts[key]
        fine_mask=t.from_numpy(mask).cuda()
        sub=t.where(fine_mask,h,l)
        ref=[t.where(fine_mask.view((1,n,1) if 3<=i<=5 else (n,)+(1,)*(x.ndim-1)),x,y)
             for i,(x,y) in enumerate(zip(fine,coarse,strict=True))]
        tests={}
        for mode in order:
            x=call(mode,sub)
            y=call(mode,sub)
            if mode not in ("scalar","warp"):
                check(not b.bad.any().item() and np.array_equal(b.order.cpu().numpy(),permute(mask)),
                      "changed request or private quota")
            issue=difference(ref,x)
            repeat=difference(x,y)
            near=int((x[-2]<=1.e-3).sum())
            bad=int((x[-1]<0).sum())
            check(all(bool(t.isfinite(v).all()) for v in x+y),"nonfinite output")
            tests[mode]=dict(first=issue,repeat=repeat,near=near,bad=bad,
                             eligible=not(issue or repeat or near or bad),hashes=[signature(v) for v in x],
                             newton=int(x[-1].sum()),ms=[])
        # Each mode occupies every timing position. Second block reverses the order.
        for i in range(2*len(order)):
            offset=i%len(order)
            seq=order[offset:]+order[:offset]
            for mode in seq:
                tests[mode]["ms"].append(call(mode,sub,True))
        for mode,row in tests.items():
            row["median_ms"]=statistics.median(row["ms"])
        base=tests["scalar"]
        for row in tests.values():
            row["gain"]=base["median_ms"]/row["median_ms"] if base["eligible"] and row["eligible"] else None
        rows[key]=dict(mask=signature(sub),reference=[signature(z) for z in ref],methods=tests)
        print(n,hi,lo,key,{k:round(v["median_ms"],4) for k,v in tests.items()},flush=True)
    return dict(eligible=all(x["eligible"] for v in rows.values() for x in v["methods"].values()),
                rows=rows,device=t.cuda.get_device_name(0),free_total=t.cuda.mem_get_info(),
                scope="Archived requests. One action. Synchronized wall includes partition and routing. No selector, general contacts, PPO or judge.")
