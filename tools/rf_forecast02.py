"""Rolling prediction audit on the randomized arms. CPU only, no updates to any training job."""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import math
import sys

if __name__=="__main__":
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from robofidelity import credit02
from tools.rf_pool import check,read,sha
from tools.rf_drift29 import receipt
from tools import rf_review27 as stats,rf_cross02 as first


def forecast(x):
    """Predict *before* receiving the outcome. Targets are only proxy moments."""
    import numpy as np
    y=np.asarray(x,dtype=np.float64)
    check(len(y)>credit02.WARM and y.ndim==3 and y.shape[1]==4 and np.isfinite(y).all(),"labeled updates")
    hist=np.zeros((2,4,y.shape[2]),dtype=np.float64)
    predictions=np.empty_like(y)
    best=np.empty(len(y),dtype=int)
    bottom=np.empty(len(y),dtype=int)
    for u,v in enumerate(y):
        predictions[u]=hist.mean(0)
        rank=credit02.signed_scores(hist)
        best[u]=int(np.argmax(rank))
        bottom[u]=int(np.argmin(rank))
        hist[u%2]=credit02.DECAY*hist[u%2]+(1.-credit02.DECAY)*v
    return predictions,best,bottom,hist


def sufficient(x):
    """Quadratic risk differences, directional contrast and future scale, before normalization."""
    import numpy as np
    y=np.asarray(x,dtype=np.float64)
    p,b,w,h=forecast(y)
    all_ids=np.arange(len(y))
    centered=y-y.mean(1,keepdims=True)
    pc=p-p.mean(1,keepdims=True)
    orientation=p.mean(1)
    channels={
        "p2":(p*p).sum((1,2)),"py":(p*y).sum((1,2)),"y2":(y*y).sum((1,2)),
        "pc2":(pc*pc).sum((1,2)),"pcy":(pc*centered).sum((1,2)),
        "yc2":(centered*centered).sum((1,2)),
        "best_minus_mean":(orientation*centered[all_ids,b]).sum(1),
        "best_minus_last":(orientation*(y[all_ids,b]-y[all_ids,w])).sum(1)}
    # Flip the sign of each entire update independently. This preserves every
    # update's scale and within-update covariance, and removes signed alignment
    # over time. The expected loss under those signs has a closed form.
    for src,dst in (("y2","null_p2"),("yc2","null_pc2")):
        variance=[0.,0.]
        predicted=[]
        for u,energy in enumerate(channels[src]):
            predicted.append(.25*sum(variance))
            variance[u%2]=credit02.DECAY**2*variance[u%2]+(1-credit02.DECAY)**2*energy
        channels[dst]=np.array(predicted)
    ranges={"all":(credit02.WARM,len(y))}
    if len(y)==512:
        ranges.update({str(u):(max(credit02.WARM,u-128),u) for u in (128,256,384,512)})
    out={}
    for key,(a,b) in ranges.items():
        out[key]={k:float(v[a:b].sum()) for k,v in channels.items()}
        out[key]["n"]=b-a
    return out,h


def scale(rows):
    """The constrained scalar least-squares solution estimated only on the first randomized block."""
    def coefficient(a,b):
        denom=math.fsum(r[a] for r in rows)
        return min(1.,max(0.,math.fsum(r[b] for r in rows)/denom)) if denom>0 else 0.
    return dict(raw=coefficient("p2","py"),centered=coefficient("pc2","pcy"))


def improvement(row,coef,center=False):
    p2,py=(("pc2","pcy") if center else ("p2","py"))
    return 2*coef*row[py]-coef*coef*row[p2]


def audit(rows,fit):
    """Resample independent identities inside their own block, never the 512 time points."""
    def decision(key,center,c):
        den,py,y2=("pc2","pcy","yc2") if center else ("p2","py","y2")
        x=[v[key] for v in rows]
        values=[improvement(r,c,center)/r["n"] for r in x]
        result=stats.summary([[0.]*len(values)],[values])
        p=math.fsum(r[den] for r in x)
        truth=math.fsum(r[y2] for r in x)
        cross=math.fsum(r[py] for r in x)
        null=math.fsum(r["null_"+den] for r in x)
        return dict(per_update=result,identities_helped=sum(v>0 for v in values),
                    ratio_to_zero_error=(1.-(2*c*cross-c*c*p)/truth if truth>0 else None),
                    expected_sign_shuffle_ratio=1.+c*c*null/truth if truth>0 else None,
                    angle_cosine=cross/(p*truth)**.5 if p*truth>0 else None)
    result={}
    for key in rows[0]:
        result[key]=dict(unshrunk=decision(key,False,1.),within=decision(key,True,1.),
                         scaled=decision(key,False,fit["raw"]),scaled_within=decision(key,True,fit["centered"]))
        for k in ("best_minus_mean","best_minus_last"):
            result[key][k]=stats.summary([[0.]*len(rows)],[[v[key][k]/v[key]["n"] for v in rows]])
    return result


def project(root,robot,block,locked=None,matched=False):
    """Read only the unmodified random assignment for estimating predictive fidelity."""
    import numpy as np
    check(block in (0,1) and robot in first.ROBOTS,"native study")
    d=root/("shadow02" if matched else "cross02")
    tag="neutral" if matched else "random"
    samples={}
    proofs={}
    intervals={}
    for s in first.SEEDS[12*block:12*(block+1)]:
        key=f"{robot}-{s}-neutral" if matched else f"train-{robot}-{s}-random"
        v=receipt(d,key)
        check(v["job"]["arm"]==tag and v["job"]["seed"]==s and v["job"]["robot"]==robot,
              "randomized arm only")
        folder=d/"runs"/key
        f=folder/"inputs.npz"
        check(sha(f)==v["inputs"] and v["work"]["steps"]==3276800,"moments or physical budget")
        with np.load(f,allow_pickle=False) as a:
            moments=a["moment"]
            signal=a["signal"]
        check(moments.shape==(512,4,29 if robot=="g1" else 8),"moment shape")
        raw,final=first.replay_masks(512,moments.shape[-1],s,robot,"random",signal,moments)
        check(v["requests"]==hashlib.sha256(raw).hexdigest()==sha(folder/"requests.bin")
              and final==v["final_credit"],"stored action requests")
        observed,last=sufficient(moments)
        check(last.tolist()==v["final_credit"]["history"],"lag mismatch")
        samples[str(s)]=observed
        proofs[str(s)]=dict(moments=v["inputs"],requests=v["requests"],initial=v["initial"])
        if matched:
            census=v["probes"]["census"]
            check(len(census)==16 and v["probes"]["extra_steps"]==40960,"matched audit")
            intervals[str(s)]=census
    if block==0:
        check(locked is None,"fit source must be block 0")
        coefficients=scale([row["all"] for row in samples.values()])
    else:
        check(locked and locked["block"]==0 and locked["robot"]==robot and
              locked["arm"]==tag and locked["source_plan"]==sha(d/"plan.json") and
              not set(locked["by_id"])&set(samples),"fit and trial identities must differ")
        coefficients=locked["fit"]
    return dict(block=block,robot=robot,arm=tag,by_id=samples,fit=coefficients,proof=proofs,census=intervals,
                source_plan=sha(d/"plan.json"),results=audit(list(samples.values()),coefficients),
                estimator="EMA over private previous updates. Improvement is zero prediction MSE minus model MSE.",
                scope="Native simulation. No result on policy qualification or GPU wall time.")


def behavior(root,robot,block):
    """Rebuild strict native scores, severity strata and wall times from each training receipt."""
    d=root/"cross02"
    native=receipt(d,f"summary-{robot}-{block}")
    check(native["eligible"] and native["scenarios"]==192,"native score")
    ids=first.SEEDS[block*12:block*12+12]
    cases={}
    for s in ids:
        pair=receipt(d,f"pair-{robot}-{s}")
        common=set()
        for arm in first.MODES:
            key=f"train-{robot}-{s}-{arm}"
            tr=receipt(d,key)
            check(sha(d/"runs"/key/"u512.pt")==tr["points"]["512"]["sha256"]
                  and sha(d/"runs"/key/"progress.json")==tr["progress"],"native checkpoint")
            z=tr["terminal"]
            common.add((tr["initial"],tuple(q["rng"] for q in tr["points"].values()),
                        json.dumps([q["strength"] for q in z])))
            trials=[first.old.prior.collapse(robot,z[i:i+2])[0] for i in (0,2)]
            check(trials==pair["arms"][arm]["panels"],"case breakdown")
            item={k:sum(q[k] for q in trials) for k in ("success","unsafe")}
            item["bins"]=[[sum(q["bins"][i][j] for q in trials) for j in range(3)] for i in range(3)]
            item["time"]=tr["train_s"]
            item["steps"]=tr["work"]["steps"]
            cases.setdefault(arm,{})[str(s)]=item
        check(len(common)==1,"unpaired episode, RNG or initial conditions")
    totals={}
    for arm,rows in cases.items():
        z={k:sum(q[k] for q in rows.values()) for k in ("success","unsafe")}
        check(z==native["totals"][arm],"changed native scores")
        strata=[[sum(q["bins"][i][j] for q in rows.values()) for j in range(3)] for i in range(3)]
        check(sum(q[0] for q in strata)==len(ids)*192,"strata cover")
        totals[arm]=dict(**z,strata=strata,train_s=sum(q["time"] for q in rows.values()),
                         physics_steps=sum(q["steps"] for q in rows.values()))
    contrasts={}
    for a,b in (("signed","random"),("signed","physical"),("signed","fixed1"),("stable","mixed"),
                ("mixed","random"),("physical","random"),("mixed","fixed1")):
        def matrix(k,metric):
            return [[100*cases[k][str(s)][metric]/192 for s in ids]]
        z={m:stats.summary(matrix(b,m),matrix(a,m)) for m in ("success","unsafe")}
        if a+"-vs-"+b in native["paired_pp"]:
            check(z==native["paired_pp"][a+"-vs-"+b],"paired intervals")
        contrasts[a+"-vs-"+b]=z
    controls={k:{f:sum(z["result"][f] for z in v) for f in ("success","unsafe")}
              for k,v in native["fixed_controls"].items()}
    return dict(seeds=ids,totals=totals,trajectories=cases,contrasts=contrasts,controllers_once=controls,
                strata_order=["trials","success","unsafe"],source=sha(d/f"receipts/summary-{robot}-{block}.json"),
                formal_speedup=None)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("block",type=int,choices=(0,1))
    p.add_argument("--lock",type=Path)
    p.add_argument("--matched",action="store_true")
    args=p.parse_args()
    check(bool(args.lock)==bool(args.block),"block 1 requires the locked block 0 result")
    source=read(args.lock) if args.lock else {}
    results={}
    for robot in first.ROBOTS:
        results[robot]=dict(proxy=project(args.root,robot,args.block,source.get(robot,{}).get("proxy"),args.matched))
        if not args.matched:
            results[robot]["behavior"]=behavior(args.root,robot,args.block)
    print(json.dumps(results,sort_keys=True,allow_nan=False))
