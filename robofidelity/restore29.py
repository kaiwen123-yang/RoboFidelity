"""Private per-policy allocation for the 24-seat development controls."""
from __future__ import annotations
from unittest.mock import patch
from robofidelity import budget27 as b, router27
from tools.rf_pool import check

# Update ranges are zero based, stop exclusive. The first four have equal work.
WINDOWS={"front":(0,64),"middle":(224,288),"late":(448,512),"spread":None}
ADDED={"tail256":(384,256),"tail512":(448,512)}
MATCHED=("uniform","swap16","opposite16","signal","energy","blend")
PRICED=("control","tight","insured")
ORIGINAL=b.allocate
Base=b.Demand


def window(arm,u):
    check(0<=u<512,"private update")
    if arm=="spread":
        return u%8==7
    left,right=WINDOWS[arm]
    return left<=u<right


def size(arm,u,default):
    if arm in WINDOWS:
        return 256 if window(arm,u) else 128
    if arm in ADDED:
        start,k=ADDED[arm]
        return k if u>=start else default
    if arm in MATCHED:
        return 128
    if arm=="exercise":
        return (128,256,512)[u%3]
    check(arm in PRICED,"allocation arm")
    return default


def private_random(t,device,identities):
    return t.stack([t.rand(512,device=device,generator=t.Generator(device=device).manual_seed(
        63000000000+int(seed)*10000+int(u))) for seed,u in identities])


def urgency(t,s,p,cmd):
    # Physical measurements before the first solve. The command is for the current tick.
    speed=cmd[:,0]
    along=p.heading.cos()*s.v[:,0]+p.heading.sin()*s.v[:,1]
    error=(along-speed).abs().clamp(max=.5)*2
    movement=s.v[:,:2].norm(dim=1).clamp(max=.5)*2
    tilt=(s.q[:,4].square()+s.q[:,5].square()).clamp(max=.25)*4
    return (error+(speed==0)*movement+tilt).reshape(-1,512)


def masks(t,name,scores,base,old,ids,signal=None):
    # Integration with b.allocate: always start with the exact old price and stable order.
    if name in ("control","tight"):
        return base,old
    device=scores.device
    if name in WINDOWS or name=="exercise":
        quota=t.tensor([size(name,u,128) for _,u in ids],dtype=old.dtype,device=device)
    elif name in ADDED:
        start,k=ADDED[name]
        tail=t.tensor([u>=start for _,u in ids],dtype=t.bool,device=device)
        quota=t.where(tail,k,old)
    elif name=="insured":
        quota=old
    else:
        check(name in MATCHED,"ranker")
        quota=t.full_like(old,128)
    def top(x,n):
        idx=t.argsort(x,dim=1,descending=True,stable=True)
        return t.zeros_like(x,dtype=t.bool).scatter_(1,idx,t.arange(512,device=device)[None,:]<n[:,None])
    if name in WINDOWS or name in ADDED or name in ("exercise","energy"):
        return top(scores,quota),quota
    noise=private_random(t,device,ids)
    draw=top(noise,quota)
    if name=="uniform":
        return draw,quota
    if name in ("blend","insured"):
        # Keep 3/4 of each roster by energy, fill the rest without replacement.
        main=top(scores,quota*3//4)
        return main|top(noise.masked_fill(main,-1.),quota-quota*3//4),quota
    if name=="signal":
        return top(signal,quota),quota
    ranked=signal if name=="swap16" else -signal
    delta=t.full_like(quota,16)
    remove=top((-ranked).masked_fill(~draw,-t.inf),delta)
    add=top(ranked.masked_fill(draw,-t.inf),delta)
    return (draw&~remove)|add,quota


def policy_class(arm):
    class Local(Base):
        def choose(self,p,j,cmd,z,action):
            if j!=0:
                return super().choose(p,j,cmd,z,action)
            t=self.tt
            ids=[(int(a["seed"]),int(a["update"]))for a in p.slot]
            self.logical=[u for _,u in ids]
            def select(scores,costs,price,rule,alternate=None):
                check(rule=="priced" and len(ids)==len(scores),"source tariff")
                take,q,gains=ORIGINAL(scores,costs,price,rule,alternate)
                sig=urgency(t,self,p,cmd) if arm in ("signal","swap16","opposite16") else None
                take,count=masks(t,arm,scores,take,q,ids,sig)
                self.proposed=q
                self.valid_extra=t.isfinite(sig).all() if sig is not None else None
                return take,count,gains
            with patch.object(b,"allocate",select):
                return super().choose(p,j,cmd,z,action)

        def audit(self):
            row=router27.Router.audit(self)
            raw=self.proposed.tolist()
            q=self.private_quota.tolist()
            check(self.valid_extra is None or bool(self.valid_extra),"physical signals")
            check(q==[size(arm,u,v) for u,v in zip(self.logical,raw,strict=True)] and
                  all(x in (64,128,256,512) for x in q) and row["high"]==32*sum(q),"actual private work")
            return dict(**row,quota=q,proposed=raw,ages=self.ages,gains=self.gains.cpu().tolist())
    return Local
