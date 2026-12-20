"""Compare exact state and feedback before paired full-action throughput tests."""
from pathlib import Path
from statistics import median
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools.rf_speed_trace import wp,t,init,fit,gpu,bank,cold,check,save,digest
from tools.rf_accel_probe import observe,masks
from tools import rf_fuse_exec as execution
from robofidelity import fuse_line

CASES=("fine","low","serial","shared","pack","rotate","two","dual")


def equal(ref,actual):
    mismatch={}
    check(ref.keys()==actual.keys(),"fields")
    for k,v in actual.items():
        x=ref[k]
        check(x.shape==v.shape and v.dtype==x.dtype,"structure")
        if not t.equal(x.contiguous().view(t.uint8),v.contiguous().view(t.uint8)):
            idx=(x.contiguous().view(t.uint8)!=v.contiguous().view(t.uint8)).reshape(len(x),-1)
            mismatch[k]=dict(worlds=int(idx.any(1).sum()),first=int(idx.any(1).int().argmax()))
    return mismatch


def report(rows,k,b):
    r=[x["ms"][k]/x["ms"][b] for x in rows]
    return dict(ref=b,wins=sum(v<1 for v in r),pairs=len(r),
                median_pct=100*(1-median(r)),pooled_pct=100*(1-sum(x["ms"][k] for x in rows)/
                sum(x["ms"][b] for x in rows)))


def run(root,label,n,blocks,kernel,seed,cases):
    dest=root/"results"/(label+".json")
    check(not dest.exists() and blocks>=2 and blocks%2==0 and cases[:4]==CASES[:4]
          and len(set(cases))==len(cases),"design")
    base,cfg=init()
    sims={}
    with fit.physics(gpu,base,"fixed") as h,fuse_line.install(kernel) as counts,t.no_grad():
        for k in cases:
            kind={"fine":"H","low":"L"}.get(k,"split")
            sims[k]=execution.implementation(root,k)(n,cfg,kind)
            print("captured",k,n,flush=True)
        data=bank(n,seed,6)
        schedule=masks(n,seed+100,6)
        for p in sims.values():
            cold(p,data)
        valid={k:True for k in cases}
        identities=[]
        for j,mask in enumerate(schedule):
            if j in (1,4):
                for p in sims.values():
                    p.reset(t.arange(n,device="cuda")%11==j)
            for k in ("fine","low"):
                execution.world.device.copy_state(sims["serial"].st,sims[k].st)
            obs={k:observe(p,p.execute(data[2][j],data[3],data[4],mask)) for k,p in sims.items() if valid[k]}
            ref={k:t.where(mask.reshape((n,)+(1,)*(v.ndim-1)),v,obs["low"][k]) for k,v in obs["fine"].items()}
            check(not ref["invalid"].any() and (obs["fine"]["qpos"]!=obs["low"]["qpos"]).any(),"uninformative")
            errors={k:equal(ref,v) for k,v in obs.items() if k not in ("fine","low")}
            for k,v in errors.items():
                valid[k]=not v
            identities.append(dict(delta=errors,warnings=int(ref["warning"].ne(0).sum())))
            print("identity",j,errors,flush=True)
            check(valid["serial"] and valid["shared"],"reference mismatch")
        methods=[k for k in cases if valid[k]]
        rows=[]
        for b in range(blocks):
            inputs=bank(n,seed+200+b,2)
            batch=masks(n,seed+300+b,2)
            i=(b//2)%len(methods)
            order=methods[i:]+methods[:i]
            if b%2:
                order.reverse()
            elapsed={}
            end={}
            for k in order:
                p=sims[k]
                cold(p,inputs)
                wp.synchronize()
                start=time.perf_counter_ns()
                for j,mask in enumerate(batch):
                    result=p.execute(inputs[2][j],inputs[3],inputs[4],mask)
                wp.synchronize()
                elapsed[k]=(time.perf_counter_ns()-start)*1e-6
                check(not result[3].any(),"invalid physics")
                if k not in ("fine","low"):
                    end[k]=observe(p,result)
            diff={k:equal(end["serial"],v) for k,v in end.items()}
            for k,v in diff.items():
                if v:valid[k]=False
            rows.append(dict(ms=elapsed,order=order,delta=diff))
            print("timed",b,{k:round(v,2) for k,v in elapsed.items()},flush=True)
        metrics={k:{ref:report(rows,k,ref) for ref in ("serial","shared","fine","low")}
                 for k in methods if valid[k]}
        if valid.get("dual") and valid.get("two"):
            metrics["dual"]["two"]=report(rows,"dual","two")
    save(dest,dict(schema="rf.fuse.routing.1",source=digest(__file__),exec=digest(execution.__file__),
                   solver=digest(fuse_line.__file__),binary=digest(root/"lib/pack.so"),n=n,methods=cases,
                   kernel=kernel,actions_per_block=2,seed=seed,identity=identities,valid=valid,rows=rows,
                   timing=metrics,hooks=h,dispatch=counts,
                   scope="Time includes mask partition, gather, physics, feedback and scatter. Shared GPU."))
    print("valid",valid,"winner vs shared",[(k,round(v["shared"]["pooled_pct"],2))
          for k,v in metrics.items()],flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),sys.argv[5],int(sys.argv[6]),
        tuple(sys.argv[7:]) or CASES)
