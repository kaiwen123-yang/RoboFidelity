"""Interleave original and optimized Go2 graphs; strict state, feedback and warning comparisons."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import hashlib
import traceback
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools.rf_speed_trace import init,fit,gpu,Plant,Trace,t,wp,bank,cold,signature,check,save,digest
from robofidelity import speed_solver as variants


def run(root,n,modes,blocks):
    base,cfg=init()
    reference=bank(n,420620,3)
    entries={};errors={};hooks={};graphs={}
    for mode in modes:
        try:
            with fit.physics(gpu,base,"fixed") as dispatch,variants.install(mode) as hook:
                sim=Plant(n,cfg)
                sim.wp=Trace(sim)
                graphs[mode]=sim
                hooks[mode]=dict(numerical=dispatch,variant=hook)
            cold(sim,reference)
            wp.capture_launch(sim.graph);wp.synchronize()
            print("captured",n,mode,flush=True)
        except Exception as exc:
            traceback.print_exc()
            errors[mode]=type(exc).__name__+" "+str(exc)[:280]
            graphs.pop(mode,None)
            if mode=="fixed":raise
    order=list(graphs)
    check(order[0]=="fixed","baseline")
    def identity(sim):
        record=signature(sim)
        for k,x in (("force",sim.wp.tr),("xy",sim.wp.xy)):
            record[k]=hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest()
        check(all(t.isfinite(x).all().item() for x in (sim.q,sim.v,sim.wp.tr,sim.wp.xy)),"finite state")
        return record
    for i in range(3):
        inputs=bank(n,330221+i,3)
        for mode,sim in graphs.items():
            cold(sim,inputs)
            data=[]
            for u in range(3):
                res=sim.step(inputs[2][u],inputs[3],inputs[4])
                wp.synchronize()
                fields=identity(sim)
                data.append(dict(h=fields,falls=int(res[1].sum()),limits=int(res[2].sum()),
                                 warnings=int(res[4].ne(0).sum())))
            if mode=="fixed":ref=data
            differences=[sorted(k for k in x["h"] if x["h"][k]!=y["h"][k]) for x,y in zip(data,ref)]
            entries.setdefault(mode,[]).append(dict(panel=i,controls=data,differences=differences))
    rates=[]
    # Independent starts every time. 20 cells = 200 equal physics substeps per timed interval.
    for b in range(blocks):
        inputs=bank(n,361100+b,2)
        rotated=order[(b//2)%len(order):]+order[:(b//2)%len(order)]
        if b%2:rotated.reverse()
        measures={}
        for k in rotated:
            sim=graphs[k]
            cold(sim,inputs)
            wp.synchronize()
            start=time.perf_counter_ns()
            for _ in range(20):wp.capture_launch(sim.graph)
            wp.synchronize()
            measures[k]=dict(ms=(time.perf_counter_ns()-start)/1e6,final=signature(sim),
                warning=int(sim.warning.ne(0).sum()))
        rates.append(measures)
        print("block",n,b,[round(r["ms"],2) for r in measures.values()],flush=True)
        time.sleep(.12)
    summary={}
    for mode in order:
        ratio=np.array([v[mode]["ms"]/v["fixed"]["ms"] for v in rates])
        steps=[row for d in entries[mode] for row in d["differences"]]
        exact=sum(v[mode]["final"]==v["fixed"]["final"] for v in rates)
        summary[mode]=dict(checked_decisions=len(steps),exact_decisions=sum(not v for v in steps),
            timed_hash_matches=exact,admissible=bool(exact==blocks and not any(steps)),
            median_ms=float(np.median([v[mode]["ms"] for v in rates])),
            median_saving_pct=float(100*(1-np.median(ratio))),wins=int((ratio<1).sum()),
            ratio_iqr=np.quantile(ratio,[.25,.75]).tolist())
    print("summary",summary,flush=True)
    return dict(width=n,requested=modes,blocks=blocks,cells=20,reference="fixed",hooks=hooks,
        errors=errors,checks=entries,rates=rates,summary=summary,tool=digest(__file__),
        variants=digest(variants.__file__),panel=digest(ROOT/"assets/panels/sensitivity_sync.npz"),
        scope="shared-card engineering test; equal substeps; validation separate from timing")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path);p.add_argument("n",type=int)
    p.add_argument("--modes",nargs="+",default=list(variants.MODES));p.add_argument("--blocks",type=int,default=12)
    p.add_argument("--label",default="kernel")
    args=p.parse_args()
    dest=args.root/"results"/f"{args.label}-{args.n}.json"
    check(not dest.exists() and args.blocks>=2 and args.modes[0]=="fixed","duplicate or incomplete")
    save(dest,run(args.root,args.n,args.modes,args.blocks))
