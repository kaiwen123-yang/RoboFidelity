"""Private online learning of a Go2 selector, independent of the roster of its neighbours."""
from __future__ import annotations

from collections import Counter
import hashlib
import time

from robofidelity import credit02, budget27, router27, restore29
from tools.rf_pool import check, sha


def horizon_scores(t, noise, batch, interval):
    """One proxy vector per world per segment; PPO and the learner streams are read only."""
    check(interval in (1, 4, 8, 16, 32) and len(noise)==32, "rollout clock")
    old,reward,term,done,boot=batch[3:8]
    s=old.shape[0]
    shape=(s,32//interval,interval,512)
    check(old.shape==(s,32,512) and all(x.shape==old.shape for x in (reward,term,done,boot)),
          "unpooled rewards")
    e=t.stack(tuple(noise),1).reshape(*shape,12).double()
    a=(reward.double()+.99*boot.double()*(~term)-old.double()).reshape(shape)
    live=(~done).reshape(shape)
    acc=t.zeros_like(a[:,:,0])
    total=t.zeros_like(e[:,:,0])
    for i in reversed(range(interval)):
        acc=a[:,:,i]+(.99*.95)*acc*live[:,:,i]
        total+=acc.clamp(-10.,10.)[...,None]*e[:,:,i]
    return (total/interval).cpu().numpy()


def fingerprint(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


class Book:
    """Decisions, history and audit records keyed only by permanent identity."""
    def __init__(self,ids,arm,interval,quota=128):
        import numpy as np
        check(interval in (1,4,8,16,32) and arm in credit02.ARMS,"registered rule")
        check(len(ids)==len(set(ids)), "duplicate policy")
        self.ids=tuple(ids)
        self.arm=arm
        self.interval=interval
        check(quota in (128,192,256),"supported per-policy budget")
        self.quota=quota
        self.state={s:credit02.Credit(512,quota,12) for s in ids}
        self.moments={s:[] for s in ids}
        self.requests={s:[] for s in ids}
        self.signals={s:[] for s in ids}
        self.used=Counter()
        self.pauses=[]
        self.np=np

    def action(self,s,u,offset,signal):
        check(self.state[s].updates==u and offset%self.interval==0 and 0<=offset<32,"history clock")
        return self.state[s].decide(signal,credit02.key("gpu",s,u,offset),self.arm)

    def update(self,ids,signals,decisions,values):
        np=self.np
        count=32//self.interval
        check(len(ids)==len(values) and len(signals)==len(decisions)==count,"rollout coverage")
        check(values.shape==(len(ids),count,512,12),"world proxy vectors")
        for i,(s,u) in enumerate(ids):
            rows=[d[i] for d in decisions]
            check(len(self.requests[s])==self.state[s].updates==u,"stale private opinion")
            actual=np.stack([r.mask for r in rows])
            self.requests[s].append(np.packbits(actual,axis=-1,bitorder="little"))
            # Signed ranking needs only the bin. Physical choices also need raw values
            # so ties in any subset remain exact.
            if self.arm in ("mixed","stable","physical"):
                order=np.stack([x[i] for x in signals]).astype("<f4")
            else:
                order=np.stack([r.bins for r in rows]).astype("u1")
            self.signals[s].append(order)
            self.moments[s].append(self.state[s].observe(list(zip(rows,values[i],strict=True))))
            self.used[s]+=sum(int(r.used_estimate) for r in rows)

    def remove(self,s):
        check(s in self.state,"duplicate departure")
        result=self.state.pop(s).state()
        self.pauses.append([s,result["updates"]])
        return result

    def restore(self,s,value,update):
        check(s not in self.state and len(self.requests[s])==update==value["updates"],"restore clock")
        self.state[s]=credit02.Credit.restore(value)

    def export(self,path,trajectory):
        np=self.np
        check(set(self.state)==set(self.ids),"lost an allocator")
        n=len(trajectory[str(self.ids[0])])
        arrays={k:np.stack([np.stack(getattr(self,k)[s]) for s in self.ids])
                for k in ("signals","moments","requests")}
        check(arrays["moments"].shape==(len(self.ids),n,4,12),"complete moments")
        # Replay every request from the recorded independent draw, rank and strictly prior moments.
        per_id={}
        for i,s in enumerate(self.ids):
            controller=credit02.Credit(512,self.quota,12)
            for u in range(n):
                for l,packed in enumerate(arrays["requests"][i,u]):
                    source=arrays["signals"][i,u,l]
                    x=source if source.dtype.kind=="f" else -source.astype(float)
                    row=controller.decide(x,credit02.key("gpu",s,u,l*self.interval),self.arm)
                    check(np.array_equal(np.packbits(row.mask,bitorder="little"),packed),
                          "observations do not reproduce the roster")
                # Verify that the compact record also matches the actual 32 solver inputs.
                take=np.unpackbits(arrays["requests"][i,u],axis=1,bitorder="little")
                sub=np.repeat(np.where(take==1,10,2).astype("<i4"),self.interval,axis=0)
                check(fingerprint(sub)==trajectory[str(s)][u]["request"],"solver handoff")
                controller.commit(arrays["moments"][i,u])
            check(controller.state()==self.state[s].state(),"recovered controller differs")
            per_id[str(s)]={name:fingerprint(v[i]) for name,v in arrays.items()}
        np.savez_compressed(path,ids=np.array(self.ids),**arrays)
        return dict(digest=sha(path),per_id=per_id,used=dict(self.used),
                    decisions=n*len(self.ids)*32//self.interval,paused=self.pauses)


def controller(book,optimize=None):
    """Return a worker class bound to exactly one development run."""
    class Online(router27.Router):
        def __init__(self,pool,backup,lib,source,route,rule,low_dt,fit,*,backend,profile,setting,models):
            import torch as t
            check(models is None and rule=="priced" and fit is None and low_dt==1. and
                  profile=="small" and setting=="seven","fixed numerics")
            super().__init__(pool,backup,lib,source,route,"event",low_dt,None,backend=backend,
                             profile=profile,setting=setting)
            # The old event selector assumes the same assignments on all 32 actions.
            # This class validates each registered interval and every actual request below.
            self.rule="online02"
            self.tt=t
            self.private_quota=t.full((pool.s,),getattr(book,"quota",128),dtype=t.long,device=pool.device)
            self.solver.private_order=budget27.private_order
            if optimize is not None:
                optimize(self)
            old_log=pool.log
            def observe(batch,stats):
                out=old_log(batch,stats)
                check([int(q["seed"]) for q in pool.slot]==[s for s,u in self.identities]
                      and all(int(q["update"])==u+1 for q,(_,u) in zip(pool.slot,self.identities,strict=True)),
                      "pre-update identities changed")
                tic=time.perf_counter()
                y=horizon_scores(t,self.noise,batch,book.interval)
                book.update(self.identities,self.signals,self.decisions,y)
                self.proxy_s=time.perf_counter()-tic
                return out
            pool.log=observe

        def choose(self,p,j,cmd,z,action):
            import numpy as np
            t=self.tt
            ids=[(int(q["seed"]),int(q["update"])) for q in p.slot]
            if j==0:
                self.identities=ids
                self.noise=[]
                self.snapshots=[]
                self.decisions=[]
                self.signals=[]
                self.host_s=0.
                self.proxy_s=None
            check(self.identities==ids and j==len(self.noise),"private clock")
            self.noise.append(z.detach())
            if j%book.interval==0:
                tic=time.perf_counter()
                a,c=t.cuda.Event(enable_timing=True),t.cuda.Event(enable_timing=True)
                a.record()
                signal=restore29.urgency(t,self,p,cmd).detach().cpu().numpy().copy()
                decisions=[book.action(s,u,j,signal[i]) for i,(s,u) in enumerate(ids)]
                take=t.from_numpy(np.stack([d.mask for d in decisions])).to(p.device)
                self.sub.copy_(t.where(take.flatten(),10,self.low))
                self.snapshots.append(self.sub.clone())
                self.signals.append(signal)
                self.decisions.append(decisions)
                c.record()
                self.durations.append((a,c))
                self.host_s+=time.perf_counter()-tic
            self.pre=self.sub.clone()

        def audit(self):
            t=self.tt
            check(self.proxy_s is not None and len(self.durations)==32//book.interval,"renewal count")
            actual=t.stack([r[0] for r in self.ledger])
            expected=t.stack(self.snapshots).repeat_interleave(book.interval,dim=0)
            check(t.equal(actual,expected) and self.solver.setting=="seven","unrequested solver change")
            row=super().audit()
            self.noise.clear()
            return dict(**row,quota=self.private_quota.tolist(),controller_s=self.host_s,proxy_s=self.proxy_s,
                        refresh_actions=book.interval,numeric=router27.NUMERICS[self.setting])
    return Online
