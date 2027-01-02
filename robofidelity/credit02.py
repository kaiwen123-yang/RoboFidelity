"""Private fixed-quota randomization. No external labels, model fitting runs or changes to PPO.

The estimand is a local actor score moment before a learner update. It is not a
long-term treatment effect. The complementary half of a roster tests whether the
estimated moment can guide learning on the next independent simulation window.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from tools.rf_pool import check

BINS = 4
WARM = 4
DECAY = .875
ARMS = ("random", "physical", "mixed", "signed", "reverse", "magnitude", "stable")


def key(*fields):
    raw = "|".join(map(str, ("rf-credit02", *fields))).encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "little") & ((1<<63)-1)


def contribution(noise, value, reward, lost, done, boot, valid=None):
    """Truncated GAE times the actor's standardized Gaussian noise. Interval-local only."""
    import numpy as np
    e = np.asarray(noise, dtype=np.float64)
    value, reward, boot = [np.asarray(v,dtype=np.float64) for v in (value,reward,boot)]
    lost, done = [np.asarray(v,dtype=bool) for v in (lost,done)]
    shape=e.shape[:2]
    check(e.ndim==3 and all(z.shape==shape for z in (value,reward,lost,done,boot))
          and shape[0] in (1,4,8,16,32) and not (lost & ~done).any(), "local decision interval")
    use=np.ones(shape, dtype=bool) if valid is None else np.asarray(valid,dtype=bool)
    check(use.shape==shape, "live training samples")
    gae = np.zeros_like(value[0])
    total=np.zeros_like(e[0])
    for i in reversed(range(len(e))):
        gae=reward[i]+.99*boot[i]*(~lost[i])-value[i]+.99*.95*gae*(~done[i])
        # The cap is on the proxy only. Never clip a learning sample in this function.
        total += (np.clip(gae,-10.,10.)*use[i])[:,None]*e[i]
    result=total/len(e)
    check(np.isfinite(result).all(), "nonfinite score")
    return result


def quantiles(signal):
    """Quartile boundaries are fixed before the random draw. Stable ties use private world id."""
    import numpy as np
    x=np.asarray(signal,dtype=np.float64)
    check(x.ndim==1 and not len(x)%BINS and np.isfinite(x).all(),"finite pre-solve signal")
    order=np.argsort(-x,kind="stable")
    group=np.empty(len(x),dtype=np.int8)
    group[order]=np.arange(len(x))//(len(x)//BINS)
    return group


@dataclass
class Decision:
    mask: object
    bins: object
    fine: object
    low: object
    scores: object
    random_seed: int
    used_estimate: bool


def contrast(outcome, bins, fine, low):
    """Horvitz-Thompson difference of within-stratum means using random probes only."""
    import numpy as np
    y=np.asarray(outcome,dtype=np.float64)
    n=len(bins)
    check(y.ndim==2 and y.shape[0]==n and np.isfinite(y).all() and
          np.array_equal(np.bincount(bins,minlength=BINS),np.full(BINS,n//BINS)),"stratum support")
    samples=np.concatenate([fine,low])
    check(len(samples)*2==n and len(fine)>0 and len(low)>0 and samples.min()>=0
          and samples.max()<n and len(np.unique(samples))==len(samples),"randomized support")
    z=np.zeros((BINS,y.shape[1]))
    # In each bin of n/BINS, inclusion probabilities are len(fine)/n and len(low)/n.
    np.add.at(z,bins[fine],y[fine]*(BINS/len(fine)))
    np.add.at(z,bins[low],-y[low]*(BINS/len(low)))
    return z


def signed_scores(history):
    """Separate adjacent updates before taking products. Longitudinal dependence can remain."""
    import numpy as np
    x,y=history
    check(x.shape==y.shape and x.ndim==2 and x.shape[0]==BINS,"moment shape")
    return .5*((x*y.mean(0)).sum(1)+(y*x.mean(0)).sum(1))


class Credit:
    """Owned by one policy. Fold choice uses private PPO update index, never a wall clock."""
    def __init__(self,n,k,d):
        import numpy as np
        check(n>0 and not n%BINS and 0<k<n and not k%2 and d>0,"fixed quota")
        self.n,self.k,self.d=n,k,d
        self.history=np.zeros((2,BINS,d),dtype=np.float64)
        self.updates=0

    def decide(self,signal,seed,arm):
        import numpy as np
        check(arm in ARMS and len(signal)==self.n,"controller")
        x=np.asarray(signal,dtype=np.float64)
        bins=quantiles(x)
        n,k=self.n,self.k
        ids=np.random.default_rng(seed).permutation(n)
        probe, free=ids[:n//2],ids[n//2:]
        fine,low=probe[:k//2],probe[k//2:]
        mask=np.zeros(n,dtype=bool)
        estimate=signed_scores(self.history)
        values=estimate.copy()
        available=self.updates>=WARM
        if arm=="physical":
            # Strong deterministic comparator. It does not generate randomized effect labels.
            mask[np.argsort(-x,kind="stable")[:k]]=True
            return Decision(mask,bins,ids[:0],ids[:0],values,seed,False)
        mask[fine]=True
        use=available and arm in ("signed","reverse","magnitude","stable")
        if arm=="stable":
            left,right=self.history
            agree=(left*right).sum(1)
            # Fall back to the matched simple selector unless its best alternative agrees in sign.
            use=use and bool(agree[estimate.argmax()]>0 and estimate.max()>0)
        if arm=="reverse":
            values=-estimate
        if arm=="magnitude":
            values=(self.history[0]*self.history[1]).sum(1)
        if use:
            rank=values[bins[free]]
            pick=free[np.argsort(-rank,kind="stable")[:k//2]]
        elif arm=="mixed" or (arm=="stable" and available):
            pick=free[np.argsort(-x[free],kind="stable")[:k//2]]
        else:
            pick=free[:k//2]
        mask[pick]=True
        check(mask.sum()==k and mask[fine].all() and not mask[low].any(),"probe accounting")
        return Decision(mask,bins,fine,low,values,seed,use)

    def observe(self, samples):
        """Commit all segment labels together after the complete update's physics has finished."""
        import numpy as np
        check(len(samples) in (1,2,4,8,32),"regular intervals")
        moments=[]
        for decision,y in samples:
            check(y.shape==(self.n,self.d),"action dimension")
            if len(decision.fine):
                m=contrast(y,decision.bins,decision.fine,decision.low)
                moments.append(m)
        check(len(moments) in (0,len(samples)), "complete support")
        moment=np.mean(moments,0) if moments else np.zeros_like(self.history[0])
        self.commit(moment)
        return moment

    def commit(self,moment):
        import numpy as np
        z=np.asarray(moment,dtype=np.float64)
        check(z.shape==(BINS,self.d) and np.isfinite(z).all(),"score estimate")
        fold=self.updates%2
        self.history[fold]=DECAY*self.history[fold]+(1.-DECAY)*z
        self.updates+=1

    def state(self):
        return dict(n=self.n,k=self.k,d=self.d,updates=self.updates,history=self.history.tolist())

    @classmethod
    def restore(cls,state):
        import numpy as np
        obj=cls(state["n"],state["k"],state["d"])
        h=np.array(state["history"],dtype=np.float64)
        check(h.shape==obj.history.shape and np.isfinite(h).all() and
              isinstance(state["updates"],int) and state["updates"]>=0, "credit checkpoint")
        obj.history=h
        obj.updates=state["updates"]
        return obj
