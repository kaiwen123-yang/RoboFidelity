"""Finite continuation diagnostics for equal-quota, nonnegative learning losses."""
from __future__ import annotations

import itertools
import math


def shares(loss):
    import numpy as np
    z=np.asarray(loss,dtype=np.float64)
    if (z.ndim!=2 or min(z.shape)<2 or not np.isfinite(z).all() or
            z.min()<0 or (z.sum(1)<=0).any()):
        raise ValueError("nonnegative and nonempty continuation losses required")
    return z/z.sum(1,keepdims=True)


def hit(values,order,k):
    import numpy as np
    if not (len(values)==len(order) and 0<k<len(values) and np.isfinite(order).all()):
        raise ValueError("selection inputs")
    ids=np.argsort(-order,kind="stable")[:k]
    return float(values[ids].sum())


def repeated(loss,k,predictors=None):
    """Average over all subsets of m independent suffixes, tested only on their complement."""
    import numpy as np
    p=shares(loss)
    r,n=p.shape
    if not 2<=r<=10 or not 0<k<n:
        raise ValueError("continuation design")
    centered=p-1/n
    # The diagonal of this Gram matrix contains suffix-specific variability and is excluded.
    gram=centered@centered.T
    u=float((gram.sum()-np.trace(gram))/(r*(r-1)))
    raw=float(np.trace(gram)/r)
    upper=[]
    cross=[]
    all_indices=set(range(r))
    for m in range(1,r+1):
        own,other=[],[]
        for indices in itertools.combinations(range(r),m):
            ranking=p[list(indices)].mean(0)
            selected=np.argsort(-ranking,kind="stable")[:k]
            own.append(float(ranking[selected].sum()))
            if m<r:
                target=p[sorted(all_indices-set(indices))].mean(0)
                other.append(float(target[selected].sum()))
        upper.append(float(np.mean(own)))
        if other:
            cross.append(float(np.mean(other)))
    if min(upper)<k/n-1e-12 or any(b>a+1e-12 for a,b in zip(upper,upper[1:])):
        raise ValueError("Jensen check")
    current={name:hit(p.mean(0),score,k) for name,score in (predictors or {}).items()}
    if any(v>upper[-1]+1e-11 for v in current.values()):
        raise ValueError("empirical optimum violated")
    return dict(n=n,k=k,reps=r,random=k/n,selected=current,in_sample=upper,cross=cross,
                repeatable_energy=u,marginal_energy=raw)


def mean(rows):
    import numpy as np
    if not rows:
        raise ValueError("empty set")
    a=rows[0]
    if not all((r["n"],r["k"],r["reps"],r["selected"].keys())==
               (a["n"],a["k"],a["reps"],a["selected"].keys()) for r in rows):
        raise ValueError("cohort scope")
    n,k=a["n"],a["k"]
    u=float(np.mean([r["repeatable_energy"] for r in rows]))
    raw=float(np.mean([r["marginal_energy"] for r in rows]))
    return dict(n=n,k=k,reps=a["reps"],random=k/n,
                in_sample=np.mean([r["in_sample"] for r in rows],axis=0).tolist(),
                cross=np.mean([r["cross"] for r in rows],axis=0).tolist(),
                selected={v:float(np.mean([r["selected"][v] for r in rows])) for v in a["selected"]},
                repeatable_energy=u,marginal_energy=raw,signal_fraction=u/raw if raw>0 else None,
                plugin_l2_ceiling=min(1.,k/n+math.sqrt(k*(n-k)/n*max(0,u))))


def ridge(features,labels):
    """Original exchange26 ridge in NumPy for identity-held-out sensitivity, not a new deployed model."""
    import numpy as np
    x,y=features.astype(float),labels.astype(float)
    if x.ndim!=3 or y.shape!=(len(x),4,512,2) or x.shape[1:]!=(512,38) or len(x)<2:
        raise ValueError("fit replicas")
    scale=y[...,0].mean((1,2)).clip(1e-14)
    target=y.mean(1)/scale[:,None,None]
    target=(target-target.mean(1,keepdims=True)).reshape(-1,2)
    x=x.reshape(-1,38)
    mu,sd=x.mean(0),x.std(0,ddof=1).clip(1e-6)
    def design(v):
        z=((v-mu)/sd).clip(-5,5)
        return np.concatenate((z,z*z,z[:,:1]*z,z[:,10:11]*z,z[:,5:6]*z,z[:,34:35]*z),axis=1)
    z=design(x).reshape(-1,512,228)
    z=(z-z.mean(1,keepdims=True)).reshape(-1,228)
    beta=np.linalg.solve(z.T@z/len(z)+.03*np.eye(z.shape[1]),z.T@target/len(z))
    return lambda v:design(v)@beta,beta
