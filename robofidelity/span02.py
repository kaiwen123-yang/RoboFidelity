"""Balanced precision exposure over 320 Franka actions. Feedback uses only paid in-training probes."""
from __future__ import annotations

from robofidelity import credit02
from tools.rf_pool import check
import math

LENGTH=320
N=16
K=4
UPDATE=32
REFRESH=8
BLOCK_UPDATES=LENGTH//UPDATE
CYCLES=51
TAIL=64
MODES=("eight","forty","eighty","shift","quartile","measure","progress","reverse","physical")
RANDOM=("eight","forty","eighty","shift")
PROBES=("measure","progress","reverse","physical")
WARM=4
RHO=.875


def order(mode,seed,cycle,scores):
    """Choose the first group and uniformly order the remaining groups. No outcome from this block."""
    import numpy as np
    check(mode in MODES and len(scores)==4 and np.isfinite(scores).all() and 0<=cycle<CYCLES,"past score")
    rng=np.random.default_rng(credit02.key("span-order",seed,cycle))
    random=rng.permutation(4)
    prefer=None
    if mode=="physical" and cycle>=WARM:
        prefer=np.array([0])
    if mode in ("progress","reverse") and cycle>=WARM:
        x=np.asarray(scores)*(1 if mode=="progress" else -1)
        prefer=np.flatnonzero(x==x.max())
    p=np.full(4,.25)
    a=int(random[0])
    if prefer is not None:
        p[:]=.125
        p[prefer]+=.5/len(prefer)
        if rng.random()>=.5:
            a=int(rng.choice(prefer))
    return [a,*map(int,random[random!=a])],p


def assignment(mode,seed,cycle,signal,scores):
    """Return one 8-action mask per row. All 16 worlds get 80 fine actions in every complete cycle."""
    import numpy as np
    check(mode in MODES and 0<=cycle<=CYCLES and np.shape(signal)==(N,) and np.isfinite(signal).all(),"rollout")
    ids=np.random.default_rng(credit02.key("span-members",seed,cycle)).permutation(N)
    tail=cycle==CYCLES
    labels=ids%4 if mode in RANDOM or tail else credit02.quantiles(signal)
    if tail:
        seq,p=[0,1,2,3],np.full(4,.25)
        steps=np.arange(TAIL//REFRESH)%4
    else:
        seq,p=order(mode,seed,cycle,scores)
        m=np.arange(LENGTH//REFRESH)
        if mode=="shift":
            steps=((m+5)//10)%4
        else:
            repeat={"eight":1,"forty":5}.get(mode,10)
            steps=(m//repeat)%4
    mask=labels[None,:]==np.array(seq)[steps,None]
    check((mask.sum(1)==K).all() and (mask.sum(0)==len(mask)//4).all(),"private budget")
    return mask,dict(order=seq,probability=p.tolist(),labels=labels.tolist(),signal=signal.tolist())


def innovation(decision,gain,baseline):
    import numpy as np
    p=np.asarray(decision["probability"])
    a=decision["order"][0]
    check(p.shape==(4,) and min(p)>=.125 and max(p)<=.625 and abs(p.sum()-1)<1e-12 and
          sorted(decision["order"])==[0,1,2,3] and math.isfinite(gain+baseline),"recorded treatment")
    return (np.eye(4)[a]-.25)*((gain-baseline)/p[a])


class History:
    """A common predictor of learning progress and a separate centered contrast vector."""
    def __init__(self,mode,seed):
        import numpy as np
        check(mode in MODES,"prespecified switch")
        self.mode=mode
        self.seed=seed
        self.scores=np.zeros(4,dtype=np.float64)
        self.mean=0.
        self.decisions=[]
        self.pending=None
        self.ready=None

    def begin(self,signal):
        check(self.pending is None and self.ready is None,"previous outcome pending")
        block=len(self.decisions)
        masks,decision=assignment(self.mode,self.seed,block,signal,self.scores)
        self.pending=dict(**decision,prior=self.scores.tolist(),baseline=self.mean,block=block)
        self.ready=masks
        return masks

    def finish(self,gain):
        check(self.pending is not None,"decision required")
        measured=self.mode in PROBES and len(self.decisions)<CYCLES
        check(measured==(gain is not None),"probe budget")
        if measured:
            error=innovation(self.pending,gain,self.mean)
            self.scores=RHO*self.scores+(1.-RHO)*error
            self.mean=RHO*self.mean+(1.-RHO)*gain
            check(abs(float(self.scores.sum()))<1e-8,"centered effect")
        self.decisions.append(dict(**self.pending,gain=gain))
        self.ready=None
        self.pending=None


def audit(mode,seed,decisions,raw):
    import numpy as np
    h=History(mode,seed)
    masks=[]
    check(0<len(decisions)<=CYCLES+1,"decision count")
    for i,d in enumerate(decisions):
        z=h.begin(np.asarray(d["signal"]))
        h.finish(d["gain"])
        check(h.decisions[-1]==d and i==d["block"],"history and outcome order")
        masks.append(z)
    actual=np.concatenate(masks,axis=0).repeat(REFRESH,axis=0)
    check(np.packbits(actual,axis=1,bitorder="little").tobytes()==raw,"all applied requests")
    resets=np.count_nonzero(actual[1:]!=actual[:-1],axis=0)
    return dict(selections=len(decisions),fine_each=int(actual[:,0].sum()),switches=int(resets.sum()),
                min_switches=int(resets.min()),max_switches=int(resets.max()),
                first_group=np.bincount([v["order"][0] for v in decisions[:CYCLES]],minlength=4).tolist(),
                final_values=h.scores.tolist())
