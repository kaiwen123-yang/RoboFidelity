"""Post-registration diagnostic only. Alternate within a width with no intervening references."""
from pathlib import Path
import sys
import time
from statistics import median
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools.rf_speed_trace import wp,t,init,fit,gpu,bank,cold,check,save,digest,load
from tools.rf_accel_probe import observe
from tools.rf_fuse_probe import equal
from tools import rf_cost_exec as engine
from robofidelity import fuse_line


def run(root):
    path=root/"results/meter.json"
    table=load(path)["table"]
    widths=(1024,1280,2560,3072)
    routes={k:table[str(k)]["route"] for k in widths}
    check(list(routes.values())==["dual","pack","pack","dual"],"control widths")
    base,cfg=init()
    rows=[]
    with fit.physics(gpu,base,"fixed") as h,fuse_line.install("mvjt") as solver,t.no_grad():
        gen=t.Generator(device="cuda").manual_seed(734419)
        sim=engine.implement(root,routes)(4096,cfg,"split")
        for k in widths:
            for mode in ("dual",routes[k]):
                sim.prepare(k,mode)
                warm=bank(4096,736911,1)
                cold(sim,warm)
                routes[k]=mode
                sim.execute(warm[2][0],warm[3],warm[4],
                            t.arange(4096,device="cuda")<k)
        wp.synchronize()
        for b in range(8):
            order=widths[b%4:]+widths[:b%4]
            if b>=4:order=order[::-1]
            data=bank(4096,716511+b,1)
            ranks=t.randperm(4096,device="cuda",generator=gen)
            for k in order:
                mask=ranks<k
                names=("auto","dual","dual","auto")
                if b%2:names=("dual","auto","auto","dual")
                samples={"dual":[],"auto":[]}
                ends=[]
                for name in names:
                    routes[k]=table[str(k)]["route"] if name=="auto" else "dual"
                    cold(sim,data)
                    wp.synchronize()
                    t0=time.perf_counter_ns()
                    y=sim.execute(data[2][0],data[3],data[4],mask)
                    wp.synchronize()
                    samples[name].append((time.perf_counter_ns()-t0)*1.e-6)
                    check(not y[3].any(),"invalid action")
                    ends.append({key:v.clone() for key,v in observe(sim,y).items()})
                for obs in ends[1:]:check(not equal(ends[0],obs),"identity")
                rows.append(dict(k=k,b=b,order=names,ms=samples))
            print("block",b,flush=True)
    stats={}
    for k in widths:
        pairs=[(sum(row["ms"]["auto"]),sum(row["ms"]["dual"])) for row in rows if row["k"]==k]
        stats[k]=dict(automatic=table[str(k)]["route"],wins=sum(a<d for a,d in pairs),
            pooled_pct=100*(1-sum(a for a,_ in pairs)/sum(d for _,d in pairs)),
            median_pct=100*(1-median(a/d for a,d in pairs)))
    save(root/"results/pair.json",dict(schema="rf.cost.interleave.1",source=digest(__file__),
         routing=digest(engine.__file__),meter=digest(path),dispatch=solver,hooks=h,
         seed=716511,rank_seed=734419,rows=rows,stats=stats,
         scope="Follow-up ABBA/BAAB on the two actual switches and two unchanged controls. "
               "Never used to refit prices or change eligibility. Co-resident GPU."))
    print(stats,flush=True)


if __name__=="__main__":run(Path(sys.argv[1]))
