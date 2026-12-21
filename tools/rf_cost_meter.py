"""Match widths within blocks, then actually switch captured plans on unseen states."""
from pathlib import Path
import sys
import statistics
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools.rf_speed_trace import wp,t,init,fit,gpu,bank,cold,check,save,digest,load
from tools.rf_accel_probe import observe
from tools.rf_fuse_probe import equal
from tools import rf_cost_exec as engine
from robofidelity import private21 as policy,fuse_line

PRICES=(0,896,1024,1152,1280,1408,2048,3072,4096)


def run(root):
    base,cfg=init()
    files=[root/"results"/(k+".json") for k in ("grid","extension")]
    table=policy.table(map(load,files))
    auto={k:v["route"] for k,v in table.items()}
    route=dict(auto)
    panels=[]
    checks=[]
    with fit.physics(gpu,base,"fixed") as h,fuse_line.install("mvjt") as solver,t.no_grad():
        gen=t.Generator(device="cuda").manual_seed(312160)
        start=time.perf_counter()
        sim=engine.implement(root,route)(4096,cfg,"split")
        for k in policy.WIDTHS:
            sim.prepare(k,auto[k])
            if k not in (0,4096):sim.prepare(k,"dual")
        wp.synchronize()
        cold_s=time.perf_counter()-start
        print("capture",cold_s,t.cuda.mem_get_info(),flush=True)
        ev0,ev1=t.cuda.Event(enable_timing=True),t.cuda.Event(enable_timing=True)
        ev0.record()
        ev1.record()
        def measure(x,j,mask):
            wp.synchronize()
            start=time.perf_counter_ns()
            ev0.record()
            r=sim.execute(x[2][j],x[3],x[4],mask)
            ev1.record()
            wp.synchronize()
            wall=(time.perf_counter_ns()-start)*1e-6
            check(not r[3].any(),"invalid")
            return r,wall,ev0.elapsed_time(ev1)
        # Same shuffled worlds, nested masks. Each position appears once in each direction.
        for b in range(18):
            i=b//2
            order=PRICES[i:]+PRICES[:i]
            if b%2:order=order[::-1]
            x=bank(4096,312710+b,1)
            ranks=t.randperm(4096,generator=gen,device="cuda")
            row=dict(order=order,ms={},cuda_ms={})
            for k in order:
                cold(sim,x)
                _,row["ms"][str(k)],row["cuda_ms"][str(k)]=measure(x,0,ranks<k)
            panels.append(row)
            print("price",b,round(row["ms"]["1024"],1),flush=True)
        for k in PRICES:
            ratio=statistics.median(row["ms"][str(k)]/row["ms"]["1024"] for row in panels)
            table[k]["paired_ms"]=ratio*statistics.median(row["ms"]["1024"] for row in panels)
        # Real changes of width from one action to the next. Cold only at block start.
        # Reverse both order and implementation order, and include partial resets.
        ref_high=engine.BASE(4096,cfg,"H")
        ref_low=engine.BASE(4096,cfg,"L")
        for b in range(2):
            order=list(policy.WIDTHS)
            perm=t.randperm(len(order),generator=gen,device="cuda").tolist()
            order=[order[i] for i in perm]
            x=bank(4096,314811+b,len(order))
            masks=[t.randperm(4096,generator=gen,device="cuda")<k for k in order]
            labels=("auto","dual") if not b else ("dual","auto")
            evidence=[]
            for label in labels:
                cold(sim,x)
                for j,(k,mask) in enumerate(zip(order,masks,strict=True)):
                    if j%7==4:sim.reset(t.arange(4096,device="cuda")%11==b)
                    mode=auto[k] if label=="auto" or k in (0,4096) else "dual"
                    route[k]=mode
                    if label==labels[0]:
                        obs=[]
                        for p in (ref_high,ref_low):
                            engine.device.copy_state(sim.st,p.st)
                            obs.append(observe(p,p.execute(x[2][j],x[3],x[4],mask)))
                        expected={f:t.where(mask.reshape((4096,)+(1,)*(v.ndim-1)),v,obs[1][f])
                                  for f,v in obs[0].items()}
                        evidence.append(expected)
                        checks.append(dict(block=b,j=j,k=k,ms={},cuda_ms={},delta={}))
                    row=checks[b*len(order)+j]
                    y,row["ms"][label],row["cuda_ms"][label]=measure(x,j,mask)
                    row["delta"][label]=equal(evidence[j],observe(sim,y))
                    check(not row["delta"][label],str(row))
            print("switch",b,flush=True)
    total={k:sum(x["ms"][k] for x in checks) for k in labels}
    save(root/"results/meter.json",dict(schema="rf.cost.meter.1",source=digest(__file__),
        routing=digest(engine.__file__),binary=digest(root/"lib/pack.so"),plan=digest(policy.__file__),
        grids=[digest(p) for p in files],table=table,panels=panels,switches=checks,ms=total,
        saving_pct=100*(1-total["auto"]/total["dual"]),capture_s=cold_s,hooks=h,dispatch=solver,
        scope="Co-resident GPU, pricing uses 18 matched blocks. Two held-out sequences. No PPO claim."))
    print("totals",total,flush=True)


if __name__=="__main__":run(Path(sys.argv[1]))
