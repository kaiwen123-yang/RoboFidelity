"""Single-identity learning alarms. The evaluator is never an input to decide()."""
from __future__ import annotations
from tools.rf_pool import check

ALPHA=.25
CUTS=(256,320,384,448)
CHANNELS=("reward","speed_mae","falls","joint_limits","exchanges","locked","grad_norm","std")


def features(rows):
    """Two equal consecutive windows. Last level and signed change, no future data."""
    import numpy as np
    a=np.asarray(rows,dtype=float)
    check(a.ndim==2 and len(a)>=2 and len(a)%2==0 and np.isfinite(a).all(),"history")
    first,last=np.split(a,2)
    x=last.mean(0)
    return np.r_[x,x-first.mean(0)].tolist()


def fit(x,y):
    """Ridge on the training fold alone. No data-dependent tuning."""
    import numpy as np
    a,b=np.asarray(x,float),np.asarray(y,float)
    check(a.ndim==b.ndim==2 and len(a)==len(b)>=2 and
          np.isfinite(a).all() and np.isfinite(b).all(),"fit data")
    center=a.mean(0)
    scale=a.std(0).clip(1e-6)
    z=((a-center)/scale).clip(-4,4)
    u=z.mean(0)
    z=z-u
    v=b.mean(0)
    coef=np.linalg.solve(z.T@z+len(a)*ALPHA*np.eye(z.shape[1]),z.T@(b-v))
    check(np.isfinite(coef).all(),"fit finite")
    return dict(center=center.tolist(),scale=scale.tolist(),adjust=u.tolist(),
                bias=v.tolist(),coef=coef.tolist())


def predict(model,x):
    import numpy as np
    a=np.asarray(x,float)
    check(a.shape==(len(model["center"]),) and np.isfinite(a).all(),"observation")
    z=((a-model["center"])/model["scale"]).clip(-4,4)-model["adjust"]
    y=z@np.asarray(model["coef"])+model["bias"]
    check(np.isfinite(y).all(),"prediction")
    return y.tolist()


def split(ids):
    check(len(ids)==len(set(ids)) and len(ids)%3==0 and len(ids)>=6,"balanced identity folds")
    for g in range(3):
        train=[s for i,s in enumerate(ids) if i%3!=g]
        test=[s for i,s in enumerate(ids) if i%3==g]
        yield train,test


def scorecard(truth,pred,threshold=.5):
    import numpy as np
    y,p=np.asarray(truth,dtype=int),np.asarray(pred,float)
    check(y.ndim==1 and len(y)>0 and y.shape==p.shape and
          set(y.tolist())<={0,1} and np.isfinite(p).all(),"event sample")
    cut=p>=threshold
    pos,neg=p[y==1],p[y==0]
    auc=None
    if len(pos) and len(neg):
        a=pos[:,None]-neg
        auc=float((a>0).mean()+.5*(a==0).mean())
    return dict(n=len(y),events=int(y.sum()),tp=int(y[cut].sum()),fp=int((1-y[cut]).sum()),
                missed=int(y[~cut].sum()),tn=int((1-y[~cut]).sum()),auc=auc,
                brier=float(((p.clip(0,1)-y)**2).mean()))


def alert_value(est):
    # Four predicted outcomes at a fixed horizon: low score, drop, success, fall.
    fail,drop,success,fall=(min(1.,max(0.,v)) for v in est)
    return max(fail,drop,1-success,fall)


def thresholds(x,model):
    import numpy as np
    p=[alert_value(predict(model,v)) for v in x]
    return [float(v) for v in np.quantile(p,[1/3,2/3])]


def outcomes(current,future):
    score,risk=future
    return [float(score<.5),float(current-score>=.1-1e-10),score,risk]


def fit_block(ids,x,y):
    """One model per age and per disjoint identity fold, shared by repeats of an ID."""
    check(set(x)==set(y)==set(ids),"complete paired block")
    models=[]
    for train,test in split(ids):
        matrix=[x[s] for s in train]
        model=fit(matrix,[y[s] for s in train])
        check(len(model["bias"]) in (2,4),"risk or paired effect")
        limits=thresholds(matrix,model) if len(model["bias"])==4 else None
        models.append(dict(train=train,test=test,model=model,limits=limits))
    return models


def selected(models,seed):
    a,=[m for m in models if seed in m["test"]]
    check(seed not in a["train"] and set(a["train"]).isdisjoint(a["test"]),"identity leak")
    return a


def assess(ids,models,x,y):
    pp=[predict(selected(models,s)["model"],x[s]) for s in ids]
    return dict(failure=scorecard([y[s][0] for s in ids],[p[0] for p in pp]),
                decline=scorecard([y[s][1] for s in ids],[p[1] for p in pp]),
                by_id={str(s):dict(actual=y[s],predicted=p) for s,p in zip(ids,pp,strict=True)})

# Schedules are defined in local update indices; a decision at 256 uses updates 1..256.
SETS={"watch29":("control","plain"),
      "pulse29":("draw","alert","opposite","fall","stall","fade","late"),
      "triage29":("risk384","gain384","safe384","against384","coin384","gain448","safe448"),
      "protect29":("raise","change","both","rotate","sham","backward")}
SIMPLE=("fall","stall","fade")
MODES=("control","plain")


def priority(est):
    failure,drop,success,falls=(min(1.,max(0.,a))for a in est)
    return .6*(1-success)+.2*failure+.2*drop+.5*falls


def train_models(ids,signals,responses):
    """Benchmark risk versus a single raw training signal. Every limit is fold-local."""
    import numpy as np
    blocks=fit_block(ids,signals,responses)
    for block in blocks:
        x=[signals[s] for s in block["train"]]
        predictions=[predict(block["model"],a) for a in x]
        block["priority"]=np.quantile([priority(p) for p in predictions],[1/3,2/3]).tolist()
        block["simple"]={k:float(np.quantile([simple(k,a,p)for a,p in zip(x,predictions)],2/3)) for k in SIMPLE}
    return blocks


def simple(arm,x,p):
    # Falling, speed tracking, or probability of losing ten points.
    return {"fall":x[2],"stall":x[1],"fade":p[1]}[arm]


def draw_index(seed,tag,n):
    import random
    return random.Random(f"RF29/{tag}/{seed}").randrange(n)


def input_vector(history,u):
    check(u in CUTS and len(history)==u,"decision at an update boundary")
    rows=history[-32:]
    return features([[row[k] for k in CHANNELS] for row in rows])


def profile(name):
    check(name in SETS and name!="watch29","active model")
    return "plain" if name=="pulse29" else "control"


def event(study,arm,seed,history,models):
    """Called exactly at a checkpoint, with no panels, partners or future records."""
    u=len(history)
    check(arm in SETS[study] and study!="watch29" and u in CUTS,"alarm")
    key=str(u)
    data=models[key]
    z=input_vector(history,u)
    m=selected(data["risk"],seed)
    out=predict(m["model"],z)
    p=priority(out)
    low,high=m["priority"]
    fired=p>=high
    action=0
    exchange="keep"
    effect=None
    if study=="pulse29":
        if arm in SIMPLE:
            fired=simple(arm,z,out)>m["simple"][arm]
        elif arm=="draw":
            fired=u==CUTS[draw_index(seed,"pulse",len(CUTS))]
        elif arm=="opposite":
            fired=p<=low
        elif arm=="late":
            fired=False
        # All pulse controls use precisely one block, including untriggered subjects.
        if fired or u==CUTS[-1]:
            action=256
    elif study=="triage29":
        check(u==int(arm[-3:]),"one intervention only")
        model=selected(data["effect"],seed)
        effect=predict(model["model"],z)
        a,b=effect
        fired={"gain":a>0,"safe":a>0 and b<=0,"risk":fired,"against":a<0,
               "coin":draw_index(seed,"coin",2)==0}[arm[:-3]]
        if fired:
            action=256 if u==384 else 512
    else:
        if arm=="backward":
            fired=p<=low
        elif arm=="sham":
            fired=u==CUTS[draw_index(seed,"pulse",len(CUTS))]
        if fired:
            if arm in ("raise","both","backward","sham"):
                action=256
            if arm in ("both","change"):
                exchange="swap16"
            elif arm=="rotate":
                exchange="reserve"
    return dict(u=u,alarm=bool(fired),active=bool(action or exchange!="keep"),
                proposed=action,exchange=exchange,score=p,limits=[low,high],
                prediction=out,effect=effect)


def eligible_cut(study,arm,u):
    if study=="watch29":
        return False
    return u==int(arm[-3:]) if study=="triage29" else u in CUTS


def schedule(study,arm,seed,u,history,models,events):
    if not events or not events[-1]["active"]:
        if eligible_cut(study,arm,u):
            check(u==len(history),"stale history")
            events.append(event(study,arm,seed,history,models))
    base=128 if study=="pulse29" or arm=="plain" else 0
    if events and events[-1]["active"]:
        e=events[-1]
        stop=512 if study=="triage29" else e["u"]+64
        if e["u"]<=u<stop:
            return e["proposed"] or base,e["exchange"]
    return base,"keep"


def rerun(study,arm,seed,rows,models):
    decisions=[]
    rules=[]
    for u in range(len(rows)):
        part=rows[:u] if eligible_cut(study,arm,u) else ()
        rules.append(schedule(study,arm,seed,u,part,models,decisions))
    return rules,decisions


def dispatch(t,ids,scores,take,q,plans,signal=None):
    """Modify only a private mask, retaining the cost-based quota unless forced."""
    from robofidelity.restore29 import private_random
    if not any(k or how!="keep" for k,how in plans):
        return take,q
    device=scores.device
    def top(x,n):
        j=t.argsort(x,dim=1,descending=True,stable=True)
        return t.zeros_like(take).scatter_(1,j,t.arange(512,device=device)[None,:]<n[:,None])
    forced=t.tensor([k for k,_ in plans],device=device,dtype=q.dtype)
    new=t.where(forced>0,forced,q)
    mask=t.where((forced>0)[:,None],top(scores,new),take)
    if any(m=="swap16" for _,m in plans):
        check(signal is not None,"visible state")
        selected=t.tensor([m=="swap16" for _,m in plans],device=device)
        size=t.full_like(new,16)
        add=top(signal.masked_fill(mask,-t.inf),size)
        remove=top((-signal).masked_fill(~mask,-t.inf),size)
        mask=t.where(selected[:,None],(mask&~remove)|add,mask)
    if any(m=="reserve" for _,m in plans):
        selected=t.tensor([m=="reserve" for _,m in plans],device=device)
        old=top(scores,new*3//4)
        noise=private_random(t,device,ids)
        refill=top(noise.masked_fill(old,-1.),new-new*3//4)
        mask=t.where(selected[:,None],old|refill,mask)
    return mask,new


def private_class(study,arm,models,log,events):
    from unittest.mock import patch
    from robofidelity import restore29 as r
    class Private(r.Base):
        def choose(self,p,j,cmd,z,action):
            if j:
                return super().choose(p,j,cmd,z,action)
            t=self.tt
            ids=[(int(s["seed"]),int(s["update"])) for s in p.slot]
            check(all(len(log[s])==u for s,u in ids),"private telemetry clock")
            plans=[schedule(study,arm,s,u,log[s],models,events[s]) for s,u in ids]
            def choose(scores,costs,price,rule,alt=None):
                base,q,g=r.ORIGINAL(scores,costs,price,rule,alt)
                self.old=q
                sig=r.urgency(t,self,p,cmd) if any(h=="swap16" for _,h in plans) else None
                mask,count=dispatch(t,ids,scores,base,q,plans,sig)
                self.valid_signal=t.isfinite(sig).all() if sig is not None else None
                return mask,count,g
            with patch.object(r.b,"allocate",choose):
                return super().choose(p,j,cmd,z,action)

        def audit(self):
            z=r.router27.Router.audit(self)
            quota=self.private_quota.tolist()
            check(self.valid_signal is None or bool(self.valid_signal),"finite inputs")
            check(all(n in (64,128,256,512) for n in quota) and z["high"]==32*sum(quota),"private quota")
            return dict(**z,quota=quota,proposed=self.old.tolist(),ages=self.ages,gains=self.gains.cpu().tolist())
    return Private
