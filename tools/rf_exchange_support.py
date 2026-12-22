"""Check historical single-action support without imputing unobserved outcomes."""
from pathlib import Path
from statistics import mean
import os
import sys
import torch as t
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools.rf_world_state import check,load,digest,save
from robofidelity import exchange22 as plan


def run(root):
    bank=root.parent/"blend21"
    proof=load(bank/"results/effects.json")
    check(proof["model"]==digest(bank/"results/order-model.json") and
          digest(root/"model.json")==load(root/"design.json")["model"],"binding")
    model=load(root/"model.json")
    params=plan.prepare(model,t,"cpu")
    rows=[]
    for s in plan.HOLD:
        rec=bank/"cpu"/f"seed-{s}.json"
        r=load(rec)
        check(digest(rec)==proof["subjects"][str(s)] and s not in model["dev"],"subject")
        source=plan.prior.name(s,plan.prior.ORDERS[0],"random")
        f=bank/"cpu"/(source+".json")
        check(digest(f)==r["receipts"][source],"pre-solve features")
        first=load(f)["first"]
        draw=t.tensor(first["draw"],dtype=t.long)
        x=t.tensor(first["x"],dtype=t.float32)
        selected,allowed,mu=plan.replace_slot(x,draw,params)
        observed={a["world"]:a for a in r["examples"]}
        ref=int(draw[3])
        check(ref==r["assigned"]["random"] and ref in observed,"baseline")
        def delta(j):
            return [[a-c,b-d] for (a,b),(c,d) in
                    zip(observed[j]["delta"],observed[ref]["delta"],strict=True)]
        details=[]
        for j,a in sorted(observed.items()):
            check(first["x"][j]==a["x"],"input mismatch")
            if j==ref:continue
            changes=delta(j)
            m,lower,falls,upper=plan.prior.label(changes)
            details.append(dict(candidate=j,permitted=bool(allowed[j]),mean_prediction=mu[j].tolist(),
                outcome=changes,helpful=m>0 and falls<=0,protected=lower>0 and upper<=0,
                unanimous=all(u>0 and v<=0 for u,v in changes)))
        rows.append(dict(seed=s,receipt=digest(rec),baseline=ref,proposal=int(selected),
                         allowed=int(allowed.sum()),observed=details,
                         outcome=delta(int(selected)) if int(selected) in observed else None))
    pairs=[a for row in rows for a in row["observed"]]
    proposed=[r for r in rows if r["proposal"]!=r["baseline"]]
    seen=[r for r in proposed if r["outcome"] is not None]
    def split(sub):
        return dict(total=len(sub),helpful=sum(r["helpful"] for r in sub),
                    protected=sum(r["protected"] for r in sub),unanimous=sum(r["unanimous"] for r in sub))
    report=dict(total=len(rows),proposed=len(proposed),verified=len(seen),unobserved=len(proposed)-len(seen),
              accepted=split([r for r in pairs if r["permitted"]]),
              rejected=split([r for r in pairs if not r["permitted"]]),
              all=split(pairs),observation_count=len(seen)*4)
    if seen:
        report["observed_mean"]=list(map(mean,zip(*(r for case in seen for r in case["outcome"]))))
    return dict(source=digest(__file__),frozen=digest(root/"model.json"),old=digest(bank/"results/effects.json"),
                rows=rows,summary=report,
                scope="Exploratory 224 replay. Each supported pair changes only the fourth seat at action one. "
                      "The compared alternatives were preselected by earlier heuristics. No imputations. "
                      "Pair counts are nested in 12 previously observed parents, not independent trials.")


if __name__=="__main__":
    check(__debug__ and os.getenv("CUDA_VISIBLE_DEVICES")=="-1","CPU")
    t.set_num_threads(1)
    data=run(Path(sys.argv[1]))
    save(Path(sys.argv[2]),data)
    print(data["summary"])
