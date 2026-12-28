"""Fixed-size physical decisions and signed downstream contrasts. No labels at decision time."""
from __future__ import annotations

import hashlib
import math
from tools.rf_pool import check

K=128
ROLL=32
WIDTH={"go":512,"hand":1024}
PANEL={"go":(60,72,72),"hand":(64,64,64)}
LABELS=("base","one","sixteen","other")
RULES=("base","rotate","prior","event","gain1","gain16","reverse16","safe16","all","reverseall")
SIZES={"one":1,"sixteen":16}
RIDGE=.25


def key(*fields):
    raw="|".join(map(str,("rf-seat28",*fields))).encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:8],"little") & ((1<<63)-1)


def proposal(n,seed):
    import numpy as np
    check(n in WIDTH.values(),"world count")
    rng=np.random.default_rng(seed)
    ids=rng.permutation(n)
    result={"base":ids[:K],"other":rng.permutation(n)[:K]}
    for name,m in SIZES.items():
        result[name]=np.r_[ids[:K-m],ids[K:K+m]]
    return result,ids


def private_features(robot,x):
    """Unlabelled first-action measurements only. No fitted scores, identity or future input."""
    import numpy as np
    if robot=="go":
        # moving, speed discrepancy, tilt, history of held stop, contact turnover, action change
        values=x[:,[0,18,5,12,9,34]]
    else:
        # support, axial angular speed, off-axis rate, slip speed, grasp displacement, touches
        values=x[:,[13,7,6,4,3,12]]
    values=values.astype(float)
    check(values.shape==(WIDTH[robot],6) and np.isfinite(values).all(),"features")
    return np.clip((values-values.mean(0))/values.std(0).clip(1.e-6),-4.,4.)


def difference(x,a,b):
    """Orientation: candidate b minus baseline a, same cardinality. Exactly antisymmetric."""
    import numpy as np
    check(len(a)==len(b)==K and len(set(a))==len(set(b))==K,"private roster")
    i=np.setdiff1d(b,a)
    j=np.setdiff1d(a,b)
    check(len(i)==len(j)>0,"nontrivial exchange")
    return (x[i].sum(0)-x[j].sum(0))/math.sqrt(2*len(i))


def decision(name,draw,step,signals,coef=None):
    """No policy state from another learner. One row of requests per action."""
    import numpy as np
    x=signals["x"]
    n=len(x)
    candidates,ids=proposal(n,draw)
    selected=candidates["base"]
    if name in LABELS or name=="copy":
        if step==0 and name in LABELS:
            selected=candidates[name]
    elif name=="rotate":
        mask=np.zeros((ROLL,n),dtype=bool)
        # Consecutive groups of 128, each world receives exactly 32/(n/128) actions.
        for i in range(ROLL):
            a=(i%(n//K))*K
            mask[i,ids[a:a+K]]=True
        return mask
    elif name in ("event","prior"):
        score=signals[name]
        check(score.shape==(n,) and np.isfinite(score).all(),"score")
        selected=np.argsort(-score,kind="stable")[:K]
    else:
        check(name in RULES and coef is not None,"unknown rule")
        if name in ("all","reverseall"):
            score=x@coef["sixteen"][:,0]
            selected=np.argsort(score if name=="reverseall" else -score,kind="stable")[:K]
        else:
            arm="one" if name=="gain1" else "sixteen"
            change=difference(x,selected,candidates[arm])@coef[arm]
            check(change.shape==(3,) and np.isfinite(change).all(),"control contrast")
            prefer=change[0]<0 if name=="reverse16" else change[0]>0
            if prefer and (name!="safe16" or max(change[1:])<=0):
                selected=candidates[arm]
    mask=np.zeros((ROLL,n),dtype=bool)
    mask[:,selected]=True
    return mask


def validate(mask,n):
    import numpy as np
    check(mask.dtype==np.bool_ and mask.shape==(ROLL,n) and
          (mask.sum(1)==K).all(),"128 high worlds at every action")
    return np.packbits(mask,axis=1,bitorder="little").tobytes()


def steps(robot):
    # One 20 ms Go2 action uses 100/20 substeps. A 50 ms hand action uses 25/10.
    fine,low=(100,20) if robot=="go" else (25,10)
    return ROLL*(K*fine+(WIDTH[robot]-K)*low)


def fit(records,train,held):
    """No intercept: changing the orientation of a pair must negate its prediction."""
    import numpy as np
    check(set(train).isdisjoint(held) and train and held,"held identities")
    ans={}
    for arm in SIZES:
        # Independent fitting by exchange size. Repeated suffixes/orders averaged within the same pair.
        rows=[r for r in records if r["size"]==arm]
        check({r["seed"] for r in rows}==set(train) and
              len({(r["seed"],r["age"]) for r in rows})==len(rows),"fit membership")
        x=np.asarray([r["x"] for r in rows],dtype=float)
        y=np.asarray([r["delta"] for r in rows],dtype=float)
        check(x.shape==(len(rows),6) and y.shape==(len(rows),3) and np.isfinite(x).all()
              and np.isfinite(y).all(),"fit dimensions")
        w=np.linalg.solve(x.T@x/len(x)+RIDGE*np.eye(x.shape[1]),x.T@y/len(x))
        check(np.isfinite(w).all(),"unstable regression")
        ans[arm]=w.tolist()
    return ans


def contrast(first,second,robot):
    """Percentage points of success and two risks; never combine the three with learned weights."""
    return [(z-y)*100/d for y,z,d in zip(first,second,PANEL[robot],strict=True)]
