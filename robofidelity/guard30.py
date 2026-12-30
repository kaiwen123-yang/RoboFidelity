"""Policy-private warning signals and dual tolerance controls for fixed-clock Go2."""
from __future__ import annotations
from unittest.mock import patch
from robofidelity import alert29 as learn, restore29 as old
from tools.rf_pool import check

FIELDS=("speed_mae","falls","exchanges","locked","reward","grad_norm","critic_loss","std")
CUTS=(256,320,384,448)
GRID={"7":1.e-7,"m":3.e-8,"8":1.e-8}
# First digit is the fine tier, second is the coarse tier. Never relax the cap guard.
CELL={"h8l7":"87","h7l8":"78","h8l8":"88","hml7":"m7","h7lm":"7m",
      "hmlm":"mm","h8lm":"8m","hml8":"m8","price87":"87","price78":"78"}
ARMS={
 "anchor30":("signal","full64","random64","half64","full128","front64"),
 "window30":("draw","lost","fade","either","inverse","early","late","shock"),
 "guard30":("lost64","fade64","either64","gain64","safe64","reverse64","draw64"),
 "tier30":("h8l7","h7l8","h8l8","hml7","h7lm"),
 "joint30":("repair","slip","joint","placebo","earlyonly","reset"),
 "grade30":("hmlm","h8lm","hml8","price87","price78"),
 "bridge30":("v3signal","v3tail","v3price")}
REFERENCE={"anchor30":"signal","window30":"draw","guard30":"draw64",
           "joint30":"placebo","bridge30":"v3signal"}


def numeric(arm):
    a,b=CELL.get(arm,"77")
    return 30,GRID[a],GRID[b],-1.


def history(log):
    """No outcome, future sample, or other learner. Compare with own previous 80 updates."""
    import numpy as np
    u=len(log)
    check(u in CUTS,"decision boundary")
    x=np.asarray([[v[k] for k in FIELDS] for v in log[-96:]],float)
    check(x.shape==(96,len(FIELDS)) and np.isfinite(x).all(),"window")
    smooth=x.reshape(6,16,-1).mean(1)
    z=smooth[-1]
    best=smooth[:-1].max(0)
    best[[0,1,5,6]]=smooth[:-1].min(0)[[0,1,5,6]]
    return np.r_[z,z-smooth[-2],z-best,u/512].tolist()


def targets(now,future):
    a,b=now
    c,d=future
    check(all(0<=x<=1 for x in (a,b,c,d)),"scores")
    stuck=a<.5 and c<.5
    fade=a>=.5 and a-c>=.1-1e-10
    # Continuous loss helps when major declines are scarce.
    loss=max(0.,a-c) if a>=.5 else 0.
    return [float(stuck),float(fade),loss,max(0.,d-b),a,c]


def scores(p):
    stuck,fade,loss,falls,now,future=[min(1.,max(0.,w)) for w in p]
    return [stuck+.5*max(0.,.5-future),fade+2*loss+.5*falls]


def shock(x):
    # Compare motion and learning with the same policy's preceding 16 updates.
    if len(x)==10:
        # Hand features are support, signed speed, stalling, rotation and motion.
        return sum(max(0.,sign*x[5+i]/max(.02,abs(x[i]-x[5+i])))
                   for i,sign in ((0,-1),(1,-1),(2,1)))
    n=len(FIELDS)
    check(len(x)==3*n+1,"feature layout")
    return sum(max(0.,sign*x[n+i]/max(floor,abs(x[i]-x[n+i])))
               for i,sign,floor in ((0,1,.02),(1,1,1.),(2,-1,128.),(3,-1,32.),(4,-1,1.)))


def train(rows,ids):
    import numpy as np
    result=[]
    for train_ids,test_ids in learn.split(ids):
        sub=[r for r in rows if r["seed"] in train_ids]
        check(len(sub)>0 and {r["seed"] for r in sub}==set(train_ids),"training coverage")
        model=learn.fit([r["x"] for r in sub],[r["y"] for r in sub])
        limits={}
        controls={}
        for u in sorted(set(r["u"] for r in sub)):
            z=[scores(learn.predict(model,r["x"])) for r in sub if r["u"]==u]
            limits[str(u)]=np.quantile(z,[1/3,2/3],axis=0).tolist()
            block=[r for r in sub if r["u"]==u]
            controls[str(u)]=dict(has_slide=any(r["y"][1] for r in block),
                                  threshold=float(np.quantile([shock(r["x"]) for r in block],2/3)))
        result.append(dict(train=train_ids,test=test_ids,model=model,limits=limits,controls=controls))
    return result


def warn(models,seed,u,x):
    m=learn.selected(models,seed)
    p=learn.predict(m["model"],x)
    a,b=scores(p)
    lo,hi=m["limits"][str(u)]
    c=m["controls"][str(u)]
    return dict(lost=a>hi[0],fade=c["has_slide"] and p[4]>=.5 and b>hi[1],
                shock=shock(x)>c["threshold"],calm=a<=lo[0] and b<=lo[1],
                values=[a,b],limits=[lo,hi],prediction=p)


def metrics(rows,models):
    """Pooled by cutoff, with training identities excluded from each comparison."""
    out={}
    for u in sorted(set(r["u"] for r in rows)):
        block=[r for r in rows if r["u"]==u]
        s=[warn(models,r["seed"],u,r["x"]) for r in block]
        cards={}
        for i,k in enumerate(("lost","fade")):
            truth=[int(r["y"][i]) for r in block]
            flags=learn.scorecard(truth,[int(o[k]) for o in s])
            raw=learn.scorecard(truth,[o["values"][i] for o in s])
            cards[k]={q:flags[q] for q in ("n","events","tp","fp","tn","missed")}
            cards[k]["auc"]=raw["auc"]
        out[str(u)]=cards
    return out


def envelope(a,b,fall_limit):
    """Exact optimistic bound for mixing two complete, independent endings per identity.

    Ignore dispatch cost, confirmation counts and other eligibility constraints.
    The bound can exclude an allocation scheme. It cannot qualify one or route live.
    """
    check(a and set(a)==set(b) and fall_limit>=0,"paired end states")
    frontier={0:0}
    unrestricted=0
    for s in sorted(a):
        choices=(a[s],b[s])
        check(all(type(v) is int and v>=0 for row in choices for v in row) and
              all(len(row)==2 for row in choices),"integer scores")
        unrestricted+=max(x for x,y in choices)
        step={}
        for fall,score in frontier.items():
            for x,y in choices:
                if fall+y<=fall_limit:
                    step[fall+y]=max(step.get(fall+y,-1),score+x)
        best=-1
        frontier={}
        for f,v in sorted(step.items()):
            if v>best:
                frontier[f]=v
                best=v
    return dict(unrestricted=unrestricted,fall_limit=fall_limit,best=max(frontier.values(),default=None),
                formal_speedup=None)


def choices(study,arm,seed,u,log,models,events):
    """One result per policy per 32-action update. u counts completed updates."""
    check(arm in ARMS[study] and 0<=u<512,"schedule")
    if arm in ("price87","price78","v3price"):
        return 0
    if study=="anchor30":
        if arm=="front64":return 512 if 256<=u<320 else 128
        if arm=="full128":return 512 if u>=384 else 128
        if u>=448:
            return {"signal":128,"random64":512,"half64":256,"full64":512}[arm]
        return 128
    if study in ("tier30","grade30","bridge30"):
        return 512 if arm!="v3signal" and u>=448 else 128
    first=next((q for q in events if q["u"]<448 and q["take"]),None)
    if u in CUTS and (u==448 or first is None) and (study!="guard30" or u==448):
        check(len(log)==u,"private lag")
        x=history(log)
        v=warn(models["warning"],seed,u,x)
        low,fade=v["lost"],v["fade"]
        q=dict(v,u=u)
        if u<448:
            if study=="window30":
                pick={"lost":low,"fade":fade,"either":low or fade,"inverse":v["calm"],
                      "early":u==256,"late":False,"shock":v["shock"],
                      "draw":u==CUTS[learn.draw_index(seed,"window30",3)]}[arm]
                q.update(trigger=pick,take=pick or u==384)
            else:
                check(study=="joint30","early intervention")
                pick={"repair":low,"slip":fade,"joint":low or fade,"earlyonly":low or fade,
                      "placebo":u==CUTS[learn.draw_index(seed,"early30",3)],"reset":low or fade}[arm]
                q.update(trigger=pick,take=pick)
            if q["take"]:first=q
        else:
            if study=="window30":
                pick=True
            elif study=="guard30":
                det=learn.selected(models["gain"],seed)
                a,b=learn.predict(det["model"],x)
                q["effect"]=[a,b]
                pick={"lost64":low,"fade64":fade,"either64":low or fade,"gain64":a>0,
                      "safe64":a>0 and b<=0,"reverse64":a<0,
                      "draw64":learn.draw_index(seed,"draw30",2)==0}[arm]
            else:
                pick={"repair":low,"slip":fade,"joint":low or fade,
                      "placebo":learn.draw_index(seed,"coin30",2)==0,
                      "earlyonly":False,"reset":True}[arm]
            q.update(trigger=pick,take=pick)
        events.append(q)
    if u>=448:
        check(events and events[-1]["u"]==448,"terminal protection decision")
        return 512 if events[-1]["take"] else 128
    if first and first["u"]<=u<first["u"]+64:
        if study=="joint30" and arm=="reset":
            return 512
        return 256
    return 128


def replay(study,arm,seed,rows,models):
    events=[]
    choices_log=[choices(study,arm,seed,u,rows[:u] if u in CUTS else (),models,events) for u in range(len(rows))]
    return choices_log,events


def select(t,scores,quota):
    order=t.argsort(scores,dim=1,descending=True,stable=True)
    return t.zeros_like(scores,dtype=t.bool).scatter_(1,order,t.arange(512,device=scores.device)[None,:]<quota[:,None])


def policy(study,arm,models,logs,events):
    class Private(old.Base):
        def choose(self,p,j,cmd,z,action):
            if j:
                return super().choose(p,j,cmd,z,action)
            t=self.tt
            ids=[(int(slot["seed"]),int(slot["update"])) for slot in p.slot]
            check(all(len(logs[s])==u for s,u in ids),"history ownership")
            counts=[choices(study,arm,s,u,logs[s],models,events[s]) for s,u in ids]
            def allocate(scores,costs,price,rule,alt=None):
                check(rule=="priced","price model")
                base,q,g=old.ORIGINAL(scores,costs,price,rule,alt)
                self.original_quota=q
                if not any(counts):
                    self.good=None
                    return base,q,g
                check(all(counts),"reserved tariff")
                signal=(old.private_random(t,scores.device,ids) if arm=="random64" else old.urgency(t,self,p,cmd))
                self.good=t.isfinite(signal).all()
                high=t.tensor(counts,device=scores.device,dtype=q.dtype)
                return select(t,signal,high),high,g
            with patch.object(old.b,"allocate",allocate):
                return super().choose(p,j,cmd,z,action)

        def audit(self):
            r=old.router27.Router.audit(self)
            q=self.private_quota.tolist()
            check(self.good is None or bool(self.good),"finite signal")
            check(self.solver.setting==self.setting and old.router27.NUMERICS[self.setting]==numeric(arm),"numeric tier")
            check(all(v in (64,128,256,512) for v in q) and r["high"]==32*sum(q),"logical requests")
            return dict(**r,quota=q,proposed=self.original_quota.tolist(),ages=self.ages,
                        gains=self.gains.cpu().tolist(),numeric=numeric(arm))
    return Private
