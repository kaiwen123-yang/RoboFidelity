"""Estimate marginal later control effects without reusing an evaluation seed in model fitting."""
import os
import sys
from pathlib import Path
from statistics import mean
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from robofidelity import impact21 as plan
from tools.rf_world_state import check,digest,load,save

SINGLE=("best","last","event","random")


def response(g,arm):
    a,b=g["arms"][arm],g["arms"]["minus"]
    check(a["steps"]-b["steps"]==50,"marginal dose")
    return (a["passed"][-1]-b["passed"][-1],a["falls"][-1]-b["falls"][-1],
            a["limits"]-b["limits"])


def make_rows(root,groups):
    import numpy as np
    data=[]
    for seed in plan.SEEDS:
        for u in plan.PARENTS:
            pair=[groups[plan.key(seed,u,o)] for o in plan.ORDERS]
            a,b=pair
            check(a["chosen"]==b["chosen"] and a["source"]==b["source"],"order leak")
            name=plan.key(seed,u,plan.ORDERS[0])+"-minus.json"
            first=load(root/"cpu"/name)["first"]
            check(load(root/"cpu"/(plan.key(seed,u,plan.ORDERS[1])+"-minus.json"))["first"]==first,
                  "common input")
            item=dict(seed=seed,parent=u,candidates=[],chosen=a["chosen"])
            for world in sorted(set(a["chosen"].values())):
                same=[m for m in SINGLE if a["chosen"][m]==world]
                check(all(response(g,m)==response(g,same[0]) for g in pair for m in same),"aliased outcome")
                net=first["net"][world]
                event=int(first["event"][world])
                # State and model prediction precede the first solve. No realized gradient, reward or ID.
                x=[net,mean(first["net"]),int(event>0),u/512.]
                y=[list(response(g,same[0])) for g in pair]
                item["candidates"].append(dict(world=world,x=x,delta=y,
                    target=np.asarray(y,dtype=float).mean(0).tolist()))
            data.append(item)
    return data


def fit(rows,seed):
    import numpy as np
    train=[v for g in rows if g["seed"]!=seed for v in g["candidates"]]
    x=np.array([v["x"] for v in train],float)
    y=np.array([v["target"] for v in train],float)
    mu=x.mean(0)
    sd=x.std(0).clip(.001)
    z=((x-mu)/sd).clip(-4,4)
    center=y.mean(0)
    # Fixed shrinkage, no hyper-parameter search on the four held-out identities.
    coef=np.linalg.solve(z.T@z+len(z)*.25*np.eye(z.shape[1]),z.T@(y-center))
    return dict(seed=seed,fit_seeds=sorted({g["seed"] for g in rows if g["seed"]!=seed}),
                mean=mu.tolist(),sd=sd.tolist(),center=center.tolist(),coef=coef.tolist())


def analyze(data):
    import numpy as np
    check(len(data)==12,"four seeds and three parent ages")
    fits={s:fit(data,s) for s in plan.SEEDS}
    err=[]
    naive=[]
    chosen=[]
    for g in data:
        model=fits[g["seed"]]
        check(g["seed"] not in model["fit_seeds"],"cross-fit")
        actual={v["world"]:v["target"] for v in g["candidates"]}
        for sample in g["candidates"]:
            z=((np.asarray(sample["x"])-model["mean"])/model["sd"]).clip(-4,4)
            pred=z@model["coef"]+model["center"]
            sample["forecast"]=pred.tolist()
            err.append(np.abs(pred-sample["target"]))
            naive.append(np.abs(np.array(model["center"])-sample["target"]))
        best=max(g["candidates"],key=lambda v:v["forecast"][0])
        safe=[v for v in g["candidates"] if v["forecast"][0]>0 and v["forecast"][1]<=0 and v["forecast"][2]<=0]
        pick=max(safe,key=lambda v:v["forecast"][0]) if safe else None
        g["selected"]=best["world"]
        g["guarded"]=pick["world"] if pick else None
        chosen.append(dict(seed=g["seed"],parent=g["parent"],cross=best["target"],
                    guarded=pick["target"] if pick else [0.,0.,0.],**{k:actual[i] for k,i in g["chosen"].items()}))
    by_seed={}
    for s in plan.SEEDS:
        by_seed[str(s)]={k:np.mean([r[k] for r in chosen if r["seed"]==s],0).tolist()
                         for k in (*SINGLE,"cross","guarded")}
    methods={k:np.mean([r[k] for r in by_seed.values()],0).tolist() for k in (*SINGLE,"cross","guarded")}
    observations=[x for g in data for x in g["candidates"]]
    signs={}
    for i,k in enumerate(("passed","fall","limit")):
        product=[v["delta"][0][i]*v["delta"][1][i] for v in observations]
        signs[k]=dict(same_nonzero=sum(z>0 for z in product),either_zero=product.count(0),
                      opposite=sum(z<0 for z in product))
    return dict(models=fits,samples=data,unique=len(observations),signs=signs,by_seed=by_seed,means=methods,
              mae=np.mean(err,0).tolist(),reference_mae=np.mean(naive,0).tolist(),
              abstained=sum(g["guarded"] is None for g in data))


def run(root):
    rows={}
    sources={}
    for g in plan.groups():
        k=plan.key(*g)
        path=root/"cpu"/(k+".json")
        rows[k]=load(path)
        sources[k]=digest(path)
        for m in plan.ARMS:
            check(rows[k]["arms"][m]["receipt"]==digest(root/"cpu"/(k+"-"+m+".json")),"intervention")
    final=load(root/"results/branches-24.json")
    check(final["results"]==plan.effect(list(rows.values())) and final["plan"]==digest(root/"cpu-plan.json"),
          "complete cohort")
    data=make_rows(root,rows)
    out=analyze(data)
    save(root/"results/effects.json",dict(schema="rf.impact.effects.1",source=digest(__file__),sources=sources,
        plan=final["plan"],summary=digest(root/"results/branches-24.json"),report=out,
        scope="Post-hoc CPU diagnostic. One extra high world-action, 50 substeps. Outcome deltas after "
              "32 PPO updates: successes/30, falls/36 and limits/36 as counts. Two orders averaged. "
              "Four historical seed clusters, no confirmatory inference or model promotion. "
              "Ranking restricted to the interventions actually observed; abstention changes spend."))
    print(out["means"],out["signs"],out["mae"],out["reference_mae"],flush=True)


if __name__=="__main__":
    check(__debug__ and os.environ.get("CODEX_HOOK")=="0" and os.environ.get("CUDA_VISIBLE_DEVICES")=="-1","CPU")
    run(Path(sys.argv[1]))
