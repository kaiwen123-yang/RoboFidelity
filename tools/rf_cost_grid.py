"""Calibrate on disjoint starts. The chosen paths never see the holdout times."""
from pathlib import Path
import sys
import time
import gc
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools.rf_speed_trace import wp,t,init,fit,gpu,bank,cold,check,save,digest
from tools.rf_accel_probe import observe
from tools.rf_fuse_probe import equal
from tools import rf_cost_exec as design
from robofidelity import cost21 as plan,fuse_line

N=plan.N


def invoke(p,x,mask):
    return p.execute(x[2][0],x[3],x[4],mask)


def measure(root,label,kernel,seed,train,test,widths):
    base,cfg=init()
    table={}
    rows=[]
    routes={}
    all_checks=[]
    check(train%2==test%2==0 and test>=2 and train>=4 and len(set(widths))==len(widths),"blocks")
    dest=root/"results"/(label+".json")
    check(not dest.exists(),"registration")
    with fit.physics(gpu,base,"fixed") as h,fuse_line.install(kernel) as counts,t.no_grad():
        high=design.BASE(N,cfg,"H")
        low=design.BASE(N,cfg,"L")
        sim=design.implement(root,routes)(N,cfg,"split")
        ref=bank(N,seed,1)
        cold(high,ref)
        cold(low,ref)
        sides=[observe(p,invoke(p,ref,None)) for p in (high,low)]
        gen=t.Generator(device="cuda").manual_seed(seed+5)
        totals={}
        for k in widths:
            names=plan.methods(k)
            mask=t.randperm(N,device="cuda",generator=gen)<k
            sim.io.rearrange(mask,k)
            check(t.equal(sim.io.order.long(),t.argsort(mask.int(),descending=True,stable=True)),"partition")
            expected={key:t.where(mask.reshape((N,)+(1,)*(v.ndim-1)),v,sides[1][key]) for key,v in sides[0].items()}
            check(not expected["invalid"].any(),"reference invalid")
            links={}
            for name in names:
                sim.prepare(k,name)
                routes[k]=name
                cold(sim,ref)
                actual=observe(sim,invoke(sim,ref,mask))
                links[name]=equal(expected,actual)
                if links[name]:
                    print("FIRST DIFF",k,name,links[name],flush=True)
                    raise RuntimeError("independent references")
            all_checks.append(dict(k=k,delta=links,warning=int(expected["warning"].ne(0).sum()),
                                   quotas=mask.view(8,512).sum(1).tolist()))
            group=[]
            for b in range(train+test):
                inp=bank(N,seed+100+b+(b>=train)*1000,1)
                mask=t.randperm(N,device="cuda",generator=gen)<k
                shift=(b//2)%len(names)
                order=list(names[shift:]+names[:shift])
                if b%2:order.reverse()
                ms={}
                device_ms={}
                snap=None
                for name in order:
                    routes[k]=name
                    cold(sim,inp)
                    start,stop=t.cuda.Event(enable_timing=True),t.cuda.Event(enable_timing=True)
                    wp.synchronize()
                    t0=time.perf_counter_ns()
                    start.record()
                    y=invoke(sim,inp,mask)
                    stop.record()
                    wp.synchronize()
                    ms[name]=(time.perf_counter_ns()-t0)*1e-6
                    device_ms[name]=start.elapsed_time(stop)
                    check(not y[3].any(),"invalid timed action")
                    obs=observe(sim,y)
                    if snap is None:snap={f:v.clone() for f,v in obs.items()}
                    else:
                        delta=equal(snap,obs)
                        check(not delta,str((k,b,name,delta)))
                row=dict(part="fit" if b<train else "test",k=k,b=b,ms=ms,device_ms=device_ms,order=order)
                rows.append(row)
                group.append(row)
                if b==train-1:table[str(k)]=plan.freeze(group)
            totals[str(k)]=round(t.cuda.mem_get_info()[0]/2**20)
            print("sealed",k,table[str(k)],"free",totals[str(k)],flush=True)
            wp.synchronize()
            sim.plans.clear()
            gc.collect()
        score=plan.heldout(table,[r for r in rows if r["part"]=="test" and r["k"] not in (0,N)])
    save(dest,dict(schema="rf.cost.grid.1",seed=seed,widths=widths,kernel=kernel,fit=train,test=test,
         source=digest(__file__),routing=digest(design.__file__),plan=digest(plan.__file__),
         binary=digest(root/"lib/pack.so"),identity=all_checks,rows=rows,table=table,score=score,
         free_mib=totals,hooks=h,dispatch=counts,
         scope="Co-resident D54, synchronized wall and stream events per action including host dispatch. "
               "Held-out lookup replays measured choices. PPO must test actual switches."))
    print(score,flush=True)


if __name__=="__main__":
    measure(Path(sys.argv[1]),sys.argv[2],sys.argv[3],*map(int,sys.argv[4:7]),
            tuple(map(int,sys.argv[7:])) or plan.WIDTHS)
