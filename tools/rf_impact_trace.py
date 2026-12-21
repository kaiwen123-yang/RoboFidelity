"""Replay actual early and late private masks on independent matched Go2 starts."""
from pathlib import Path
import random
from statistics import median
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools.rf_speed_trace import wp,t,init,fit,gpu,bank,cold,check,save,digest,load
from tools.rf_accel_probe import observe
from tools.rf_fuse_probe import equal
from tools import rf_impact_exec as engine
from robofidelity import deep21

N=4096


def schedules(root,seed,size):
    rng=random.Random(seed)
    jobs=[]
    sources={}
    for name in ("f2-clock","f1-joint"):
        data=root.parent/"joint20"
        p=data/"run"/name/"masks.bin"
        sources[name]=digest(p)
        check(load(data/"records"/(name+".json"))["masks"]==sources[name],"mask receipt")
        m=np.fromfile(p,dtype="u1").reshape(16384,8)
        check(np.isin(m,[0,1]).all(),"bits")
        for phase,start in (("early",0),("late",14336)):
            for j in sorted(rng.sample(range(start,start+2048),size)):
                jobs.append((name,phase,j,np.repeat(m[j].astype(bool),512)))
    p=root.parent/"cost21/run/pilot-auto/masks.bin"
    sources["private"]=digest(p)
    check(sources["private"]==load(root.parent/"cost21/records/pilot-auto.json")["masks"],"private")
    masks=np.unpackbits(np.fromfile(p,dtype="u1").reshape(64,512),axis=1)
    for j in sorted(rng.sample(range(64),size)):
        jobs.append(("private","variable",j,masks[j].astype(bool)))
    rng.shuffle(jobs)
    return jobs,sources


def measure(root,label,kernel,seed,size):
    check(label and not (root/"results"/(label+".json")).exists(),"label")
    base,cfg=init()
    cases=(*engine.LAYOUTS,"sync","repeat")
    data,source=schedules(root,seed,size)
    rows=[]
    widths=sorted(set(int(m.sum()) for _,_,_,m in data))
    with fit.physics(gpu,base,"fixed") as h,deep21.install(kernel) as counts,t.no_grad():
        tic=time.perf_counter()
        sim=engine.implement(root,"zip")(N,cfg,"split")
        high=engine.engine.BASE(N,cfg,"H")
        low=engine.engine.BASE(N,cfg,"L")
        for k in widths:
            for method in ("zip","double"):sim.build(k,method)
            print("captured",k,flush=True)
        wp.synchronize()
        capture=time.perf_counter()-tic
        print("graphs",capture,t.cuda.mem_get_info(),flush=True)
        def execute(name,x,mask,k):
            sim.layout={"sync":"zip","repeat":"olddual"}.get(name,name)
            if not sim.layout.startswith("old") and name!="sync":sim.external=k
            return sim.execute(x[2][0],x[3],x[4],mask)
        ref=bank(N,seed+410,1)
        for p in (high,low):cold(p,ref)
        a,b=[observe(p,p.execute(ref[2][0],ref[3],ref[4],None)) for p in (high,low)]
        masks={int(m.sum()):t.from_numpy(m).cuda() for _,_,_,m in data}
        identity=[]
        for k in widths:
            mask=masks[k]
            expected={f:t.where(mask.reshape((N,)+(1,)*(v.ndim-1)),v,b[f]) for f,v in a.items()}
            for name in cases:
                cold(sim,ref)
                v=execute(name,ref,mask,k)
                error=equal(expected,observe(sim,v))
                check(not error and not v[3].any(),str((name,k,error)))
            identity.append(dict(k=k,warning=int(expected["warning"].ne(0).sum())))
            print("matched",k,flush=True)
        sim.verify_slots()
        start,stop=t.cuda.Event(enable_timing=True),t.cuda.Event(enable_timing=True)
        start.record();stop.record()
        for i,(origin,phase,j,m) in enumerate(data):
            k=int(m.sum())
            x=bank(N,seed+601+i,1)
            mask=t.from_numpy(m).cuda()
            shift=(i//2)%len(cases)
            order=list(cases[shift:]+cases[:shift])
            if i%2:order.reverse()
            ms={}
            cuda={}
            snap=None
            for name in order:
                cold(sim,x)
                wp.synchronize()
                t0=time.perf_counter_ns()
                start.record()
                v=execute(name,x,mask,k)
                stop.record()
                wp.synchronize()
                ms[name]=(time.perf_counter_ns()-t0)*1.e-6
                cuda[name]=start.elapsed_time(stop)
                check(not v[3].any(),"invalid")
                obs=observe(sim,v)
                if snap is None:snap={f:r.clone() for f,r in obs.items()}
                else:
                    err=equal(snap,obs)
                    check(not err,str((origin,phase,j,i,name,err)))
            rows.append(dict(mask=origin,phase=phase,tick=j,k=k,order=order,ms=ms,cuda_ms=cuda))
            print("block",i,origin,phase,k,flush=True)
        sim.verify_slots()
    stats={}
    for phase in ("early","late","variable","mixed","all"):
        subset=[r for r in rows if r["phase"]==phase or phase=="all" or
                (phase=="mixed" and r["k"] not in (0,N))]
        if not subset:continue
        stats[phase]={}
        for name in cases:
            ratio=[r["ms"][name]/r["ms"]["olddual"] for r in subset]
            stats[phase][name]=dict(pairs=len(ratio),wins=sum(v<1 for v in ratio),
                median_pct=100*(1-median(ratio)),pooled_pct=100*(1-sum(r["ms"][name] for r in subset)/
                sum(r["ms"]["olddual"] for r in subset)))
    save(root/"results"/(label+".json"),dict(schema="rf.impact.trace.1",seed=seed,size=size,kernel=kernel,
        masks=source,source=digest(__file__),engine=digest(engine.__file__),solver=digest(deep21.__file__),
        binary=digest(root/"lib/pack.so"),methods=cases,identity=identity,rows=rows,stats=stats,
        capture_s=capture,hooks=h,dispatch=counts,
        scope="Matched starts, historical mask identities only. Not original states or policy training. "
              "Repeat duplicates olddual. Sync pays count read; replay otherwise uses known widths for new paths."))
    print("mixed vs olddual",{k:round(v["pooled_pct"],2) for k,v in stats.get("mixed",{}).items()})


if __name__=="__main__":measure(Path(sys.argv[1]),sys.argv[2],sys.argv[3],*map(int,sys.argv[4:]))
