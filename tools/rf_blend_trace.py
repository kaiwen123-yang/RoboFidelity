"""Matched workloads from long Go2 masks. Full graph setup separated from warm action timing."""
from pathlib import Path
import os
import random
from statistics import median
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
import numpy as np
from tools import rf_blend_exec as device
from tools.rf_speed_trace import t,wp,bank,cold,init,fit,gpu,load,save,digest,check
from tools.rf_fuse_probe import equal
from tools.rf_accel_probe import observe
from robofidelity import deep21

N=4096
CASES=("reference","native_s","native","common","wave","double","known","repeat")


def samples(root,seed,size):
    gen=random.Random(seed)
    jobs=[]
    sources={}
    for key in ("f1-joint","f2-clock","f2-joint"):
        base=root.parent/"joint20"
        p=base/"run"/key/"masks.bin"
        sources[key]=digest(p)
        check(load(base/"records"/(key+".json"))["masks"]==sources[key],"joint receipts")
        masks=np.fromfile(p,dtype="u1").reshape(16384,8)
        check(np.isin(masks,[0,1]).all(),"binary")
        for name,offset in (("early",0),("late",14336)):
            for i in gen.sample(range(offset,offset+2048),size):
                jobs.append((key,name,i,np.repeat(masks[i],512).astype(bool)))
    for key in ("cost21","impact21"):
        base=root.parent/key
        p=base/"run/pilot-auto/masks.bin"
        sources[key]=digest(p)
        check(load(base/"records/pilot-auto.json")["masks"]==sources[key],"private")
        masks=np.unpackbits(np.fromfile(p,dtype="u1").reshape(64,512),axis=1)
        for i in gen.sample(range(64),size):
            jobs.append((key,"private",i,masks[i].astype(bool)))
    gen.shuffle(jobs)
    return jobs,sources


def report(rows):
    result={}
    for phase in ("early","late","private","mixed","all"):
        part=[r for r in rows if phase in (r["phase"],"all") or (phase=="mixed" and r["k"] not in (0,N))]
        check(part,"empty subset")
        result[phase]={}
        for k in CASES:
            pairs=[(r["ms"][k],r["ms"]["reference"]) for r in part]
            result[phase][k]=dict(wins=sum(a<b for a,b in pairs),n=len(pairs),
                 median_pct=100*(1-median(a/b for a,b in pairs)),
                 pooled_pct=100*(1-sum(a for a,b in pairs)/sum(b for a,b in pairs)))
    return result


def run(root,label,seed,size,kernel):
    base,cfg=init()
    tasks,sources=samples(root,seed,size)
    ts=time.perf_counter()
    masks={int(m.sum()):t.from_numpy(m).cuda() for *_,m in tasks}
    rows=[]
    with fit.physics(gpu,base,"fixed") as h,deep21.install(kernel) as detail,t.no_grad():
        sim=device.implementation(root,"native")(N,cfg,"split")
        orig=device.last.implement(root,"olddual")(N,cfg,"split")
        hi=device.cost.BASE(N,cfg,"H")
        lo=device.cost.BASE(N,cfg,"L")
        for k in sorted(masks):
            if not k or k==N:continue
            for mode in ("native","common","double"):sim.prepare_path(k,mode)
            orig.build(k,"olddual")
        wp.synchronize()
        capture=time.perf_counter()-ts
        print("capture",capture,sorted(masks),flush=True)
        def perform(key,x,mask,k):
            p=orig if key in ("reference","repeat") else sim
            if p is sim:
                sim.method="wave" if key=="known" else key
                if key=="known":sim.hint=k
            cold(p,x)
            return p
        x=bank(N,seed+10,1)
        for s in (hi,lo):cold(s,x)
        a,b=[observe(s,s.execute(x[2][0],x[3],x[4],None)) for s in (hi,lo)]
        checks=[]
        for k,mask in sorted(masks.items()):
            goal={f:t.where(mask.reshape((N,)+(1,)*(v.ndim-1)),v,b[f]) for f,v in a.items()}
            for key in CASES:
                s=perform(key,x,mask,k)
                out=observe(s,s.execute(x[2][0],x[3],x[4],mask))
                err=equal(goal,out)
                check(not err and not out["invalid"].any(),str(("reference",key,k,err)))
            checks.append(dict(width=k,warnings=int(goal["warning"].ne(0).sum())))
            print("passed",k,flush=True)
        sim.verify()
        ev0,ev1=t.cuda.Event(enable_timing=True),t.cuda.Event(enable_timing=True)
        ev0.record();ev1.record()
        for i,(src,phase,tick,m) in enumerate(tasks):
            k=int(m.sum())
            mask=t.from_numpy(m).cuda()
            x=bank(N,seed+200+i,1)
            q=(i//2)%len(CASES)
            order=CASES[q:]+CASES[:q]
            if i%2:order=order[::-1]
            ms={}
            events={}
            snap=None
            for key in order:
                s=perform(key,x,mask,k)
                wp.synchronize()
                start=time.perf_counter_ns()
                ev0.record()
                out=s.execute(x[2][0],x[3],x[4],mask)
                ev1.record()
                wp.synchronize()
                ms[key]=(time.perf_counter_ns()-start)*1e-6
                events[key]=ev0.elapsed_time(ev1)
                check(not out[3].any(),"invalid")
                fields=observe(s,out)
                if snap is None:snap={f:v.clone() for f,v in fields.items()}
                else:
                    diff=equal(snap,fields)
                    check(not diff,str(("divergence",i,key,k,diff)))
            rows.append(dict(source=src,phase=phase,tick=tick,k=k,order=order,ms=ms,cuda_ms=events))
            print("block",i,src,phase,tick,k,flush=True)
        sim.verify()
    r=report(rows)
    save(root/"results"/(label+".json"),dict(schema="rf.blend.trace.1",seed=seed,size=size,kernel=kernel,
         paths=CASES,rows=rows,summary=r,capture_s=capture,checks=checks,sources=sources,
         binary=digest(root/"lib/pack.so"),source=digest(__file__),driver=digest(device.__file__),
         cuda=digest(ROOT/"robofidelity/blend21.cu"),hooks=h,dispatch=detail,
         scope="Independent starts with historical masks, not the original trajectories. Includes count sync "
               "except known. Repeat uses the unchanged original double stream. No policy conclusion."))
    print("paired mixed",[(k,round(v["pooled_pct"],2)) for k,v in r["mixed"].items()])


if __name__=="__main__":
    check(os.getenv("CODEX_HOOK")=="0" and __debug__,"isolated")
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),sys.argv[5])
