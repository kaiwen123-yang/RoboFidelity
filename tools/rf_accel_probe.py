"""Identity before timing, paired starts and equal full actions. D54 engineering only."""
from pathlib import Path
import sys
import time
import statistics
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools.rf_speed_trace import wp,t,init,fit,gpu,bank,cold,check,save,digest
from tools import rf_accel_world as world


def masks(n,seed,steps,k=128):
    gen=t.Generator(device="cuda").manual_seed(seed)
    scores=t.rand((steps,n//512,512),generator=gen,device="cuda")
    order=scores.argsort(dim=2,descending=True,stable=True)
    r=t.zeros_like(scores,dtype=t.bool).scatter_(2,order[:,:,:k],True)
    check(bool((r.sum(2)==k).all()),"quota")
    return r.view(steps,n)


def observe(p,output):
    fields=dict(p.st,ctrl=p.u,wrench=p.wrench,tr=p.wp.tr.transpose(0,1),xy=p.wp.xy.transpose(0,1))
    fields.update(zip(("up","fall","limit","invalid","warning"),output))
    return fields


def compare(a,b):
    return {k:int((x!=b[k]).sum()) for k,x in a.items() if not t.equal(x,b[k])}


def run(root,n,blocks,label):
    dest=root/"results"/(label+".json")
    check(not dest.exists() and n in (512,1024,2048,4096) and blocks>=2,"scope")
    base,cfg=init()
    with fit.physics(gpu,base,"fixed") as hook,t.no_grad():
        sims={"serial":world.BASE(n,cfg,"split"),"shared":world.SharedStep(n,cfg,"split"),
              "fine":world.BASE(n,cfg,"H"),"low":world.BASE(n,cfg,"L")}
        print("captured",n,flush=True)
        inputs=bank(n,430322,6)
        sel=masks(n,971001,6)
        for sim in sims.values():
            cold(sim,inputs)
        identity=[]
        for j,choice in enumerate(sel):
            if j in (2,4):
                reset=t.arange(n,device="cuda")%9==j
                for p in sims.values():
                    p.reset(reset)
            for name in ("fine","low"):
                world.device.copy_state(sims["serial"].st,sims[name].st)
            obs={k:observe(p,p.execute(inputs[2][j],inputs[3],inputs[4],choice)) for k,p in sims.items()}
            ref={k:t.where(choice.reshape((n,)+(1,)*(v.ndim-1)),v,obs["low"][k])
                 for k,v in obs["fine"].items()}
            row={k:compare(ref,obs[k]) for k in ("serial","shared")}
            row.update(contrast=int((obs["fine"]["qpos"]!=obs["low"]["qpos"]).sum()),
                       invalid=int(ref["invalid"].sum()),warnings=int((ref["warning"]!=0).sum()))
            identity.append(row)
            print("action",j,row,flush=True)
            if row["serial"] or row["shared"] or row["invalid"]:
                break
        valid=len(identity)==6 and all(not (r["serial"] or r["shared"] or r["invalid"]) and r["contrast"]>0
                                      for r in identity)
        records=[]
        for b in range(blocks if valid else 0):
            inputs=bank(n,360100+b,3)
            sel=masks(n,972001+b,3)
            order=list(sims)
            order=order[(b//2)%4:]+order[:(b//2)%4]
            if b%2:order.reverse()
            record={}
            end={}
            for name in order:
                p=sims[name]
                cold(p,inputs)
                wp.synchronize()
                start=time.perf_counter()
                for j,m in enumerate(sel):
                    out=p.execute(inputs[2][j],inputs[3],inputs[4],m)
                wp.synchronize()
                record[name]=(time.perf_counter()-start)*1000
                if name in ("serial","shared"):
                    end[name]=observe(p,out)
            delta=compare(end["serial"],end["shared"])
            records.append(dict(ms=record,order=order,delta=delta))
            print("block",b,record,delta,flush=True)
            if delta:
                valid=False
                break
    ratios={}
    if valid:
        for method in ("serial","fine","low"):
            r=[v["ms"]["shared"]/v["ms"][method] for v in records]
            ratios[method]=dict(median_saving_pct=100*(1-statistics.median(r)),wins=sum(z<1 for z in r),
                               pooled_pct=100*(1-sum(v["ms"]["shared"] for v in records)/
                                               sum(v["ms"][method] for v in records)))
    result=dict(schema="rf.accel.mixed.1",n=n,source=digest(__file__),implementation=digest(world.__file__),
                backend=digest(world.device.__file__),requested=blocks,identity=identity,hooks=hook,
                fields=list(ref),rows=records,admissible=valid,savings=ratios,
                scope="3 actions per block; includes packing and feedback, excludes mask creation; shared GPU")
    save(dest,result)
    print("summary",valid,ratios,flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),sys.argv[4])
