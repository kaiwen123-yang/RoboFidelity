"""Re-evaluate the four continuations per state in exchange26, without any new policy training."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from robofidelity import forecast27 as f
from tools import rf_review27 as audit
from tools.rf_pool import check,sha

AGES=(64,256,448)
PARENTS=tuple(range(2319001,2319017))
QUOTAS=(64,128,256)


def inputs(batch,age):
    import numpy as np
    states=[]
    labels={"4":[],"10":[]}
    for s in PARENTS:
        group=[]
        for i in range(4):
            k=f"label-{age}-{s}-{i}"
            rec=batch.receipt(k)
            p=f"runs/{k}/labels.npz"
            check(sha(batch.top/p)==batch.files[p]["sha256"]==rec["labels"] and
                  rec["job"]["age"]==age and rec["job"]["seed"]==s and rec["job"]["rep"]==i,"label")
            with np.load(batch.top/p,allow_pickle=False) as data:
                x=data["x"]
                check(x.shape==(512,38) and hashlib.sha256(x.tobytes()).hexdigest()==rec["x"],"inputs")
                if not i:
                    states.append(x)
                for c in labels:
                    labels[c].append(data[c])
            group.append(rec)
        check(all(len({v[n] for v in group})==1 for n in ("x","first","state"))
              and len({v["job"]["parent"] for v in group})==1 and len({v["suffix"] for v in group})==4,
              "matching origin")
    return np.stack(states),{k:np.stack(x).reshape(len(PARENTS),4,512,2) for k,x in labels.items()}


def run(base):
    import numpy as np
    batch=audit.Batch(base,"exchange26")
    table={}
    for age in AGES:
        x,ys=inputs(batch,age)
        for code,y in ys.items():
            _,calibrated=f.ridge(x,y)
            published=batch.receipt(f"fit-{age}-{code}")["model"]
            err=float(np.max(abs(calibrated-published["beta"])))
            check(err<1e-7,"full-model sanity check")
            rows={k:{} for k in QUOTAS}
            for i,s in enumerate(PARENTS):
                rest=np.arange(len(x))!=i
                predict,_=f.ridge(x[rest],y[rest])
                scores=predict(x[i])
                v=x[i]
                candidates=dict(energy=scores[:,0],exchange=scores[:,1],
                    physical=v[:,2]+v[:,3]+.01*v[:,9]+10*v[:,5],
                    event=2*(v[:,10]+v[:,11])+v[:,7]+.001*v[:,9])
                for k in QUOTAS:
                    rows[k][s]=f.repeated(y[i,:,:,0],k,candidates)
            for k in QUOTAS:
                obs=rows[k]
                avg=f.mean(list(obs.values()))
                def test(key):
                    return [[v["selected"][key]*100 for v in obs.values()]]
                pairs={"energy_vs_event_pp":audit.summary(test("event"),test("energy")),
                       "energy_vs_physical_pp":audit.summary(test("physical"),test("energy")),
                       "replica3_vs_energy_pp":audit.summary(test("energy"),
                         [[v["cross"][-1]*100 for v in obs.values()]])}
                table[f"{age}-{code}-{k}"]=dict(mean=avg,fit_max_abs_error=err,per_id=obs,contrasts=pairs)
    return dict(rows=table,inputs=batch.info(),parents=PARENTS,seed=audit.SEED,draws=audit.DRAWS,
                scope="Four fixed-parent continuations. Local mean-head energy only. No policy or deployment credit.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    result=run(args.base)
    with args.output.open("x",encoding="utf8",newline="\n") as out:
        json.dump(result,out,sort_keys=True,allow_nan=False,separators=(",",":"))
        out.write("\n")
    for k,row in result["rows"].items():
        if k.endswith("-128"):
            print(k,row["mean"])
