"""Go2 paired stimulation of a single world-action, or a sustained equal-budget intervention.
CPU/MuJoCo research branches, 16 worlds. No simulator time is charged to GPU throughput.
"""
import hashlib
import inspect
import os
from pathlib import Path
import sys
import textwrap
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools import rf_quality_branch as prior,rf_world_ppo as pr
from tools.rf_world_state import check,load,save,digest
from robofidelity import impact21 as plan,behavior
import torch as t
import numpy as np


def signature(x):
    return hashlib.sha256(x.detach().contiguous().numpy().tobytes()).hexdigest()


def rollout():
    # Only change the prior constant sample count assertion. All physical feedback,
    # noise, reward, timeouts, reset and first-action checks remain in the pinned code.
    src=textwrap.dedent(inspect.getsource(prior.Branch.rollout))
    anchor='{"high":512,"low":0}.get(self.method,128)'
    check(src.count(anchor)==1,"rollout adapter")
    scope=dict(vars(prior))
    exec(compile(src.replace(anchor,'(127 if self.arm=="minus" and it==0 else 128)'),
                 "<impact21-rollout>","exec"),scope)
    return scope["rollout"]


def score(x,heads):
    def predict(h):
        idx,m,s,b,c=h
        z=((x.index_select(1,idx)-m)/s).clamp(-5,5)
        n=z.shape[1]
        return (c+z@b[:n]+z.square()@b[n:])[:,0]
    p,g,h=[predict(m) for m in heads]
    p=p.clamp(0,1)
    return p*g.clamp_min(0)-(1-p)*h.clamp_min(0)


class Fork(prior.Branch):
    rollout=rollout()

    def __init__(self,root,spec):
        super().__init__(root.parent/"quality18",spec["seed"],spec["parent"],"L","random")
        self.arm=spec["arm"]
        self.method="probe"
        fitted=load(root.parent/"accel20/results/model.json")
        check(self.s not in fitted["trained"] and fitted["features"]==digest(behavior.__file__),"model")
        self.heads=[(t.tensor(m["columns"],dtype=t.long),*(t.tensor(m[k],dtype=t.float32)
              for k in ("mean","sd","beta","intercept"))) for m in fitted["models"]]

    def choose(self,j,cmd,obs,mu,raw,rnd,bank,history,it):
        ranked=t.argsort(rnd,descending=True,stable=True)
        fixed=t.zeros(plan.N,dtype=t.bool)
        fixed[ranked[:4]]=True
        one=(it==0 and j==0)
        sustained=(self.arm in ("event4","net4") and it<4) or self.arm=="net32"
        if not one and not sustained:return fixed
        x=behavior.features(self.q,self.v,self.hist.hist.transpose(0,1),self.hist.last,self.shape.held,
                    cmd,obs,raw,mu,self.nets[3].exp().expand_as(raw))
        net=score(x,self.heads)
        event=2*x[:,0]+x[:,1]+.001*rnd
        check(bool(t.isfinite(net).all()),"numerical score")
        if one:
            self.first_input=dict(obs=signature(obs),raw=signature(raw),action=signature(raw.tanh()),
                                  draw=ranked.tolist(),net=net.tolist(),event=event.tolist())
        if sustained:
            source=event if self.arm=="event4" else net
            return t.zeros_like(fixed).scatter_(0,t.argsort(source,descending=True,stable=True)[:4],True)
        if self.arm=="random":return fixed
        chosen=t.zeros_like(fixed)
        chosen[ranked[:3]]=True
        if self.arm!="minus":
            order={"best":net,"last":-net,"event":event}[self.arm]
            chosen[order.masked_fill(chosen,-t.inf).argmax()]=True
        return chosen


def train(root,name):
    spec=plan.cases()[name]
    prior.st.bind()
    start=time.monotonic()
    env=Fork(root,spec)
    initial=prior.fingerprint(env.nets)
    rows=[]
    tests={}
    signals={}
    for i in range(32):
        z,stats=env.rollout(i)
        replay=pr.Replay(env.nets,z,env.first,env.u+i,0,spec["order"]+i)
        values=(z["parts"],z["label"],z["done"])
        delta=replay.update(values)
        env.nets=(replay.actor,replay.critic,replay.aux,replay.ls.detach().clone(),replay.optimizer.state_dict())
        stats.update(weights=prior.fingerprint(env.nets),delta=float(delta[0].norm()),
                     permutation=signature(replay.ids))
        if i==0:
            with t.no_grad():
                returns,adv,_,_=pr.advantages(z,values)
                ratio=(t.distributions.Normal(replay.actor(replay.obs),replay.ls.exp()).log_prob(
                       replay.raw).sum(1)-replay.logp).exp()
                signals.update(first_reward=z["parts"][0].sum(-1).tolist(),returns=returns[:16].tolist(),
                       first_adv=adv[:16].tolist(),clip_after=int(((ratio<.8)|(ratio>1.2)).sum()),
                       actor_step_hash=signature(delta[0]),adam_steps=int(replay.optimizer.state[replay.ls]["step"]))
        rows.append(stats)
        if i+1 in plan.POINTS:
            tests[str(i+1)]=prior.behavior.evaluate(replay.actor,env.robot,subset=i+1==8)
        if (i+1)%8==0:print(name,"update",i+1,round(time.monotonic()-start,1),flush=True)
    check(not sum(w.number for d in (*env.robot.ds,env.robot.scratch,env.robot.geom) for w in d.warning),
          "simulation warning")
    dest=root/"cpu"/(name+".pt")
    actor,critic,aux,ls,optim=env.nets
    with dest.open("xb") as f:
        t.save(dict(spec=spec,actor=actor.state_dict(),critic=critic.state_dict(),aux=aux.state_dict(),
                    logstd=ls,optimizer=optim,updates=32),f)
    save(root/"cpu"/(name+".json"),dict(schema="rf.impact.branch.1",source=digest(__file__),spec=spec,
         parent=env.source,weights=initial,state=env.initial,first=env.first_input,signals=signals,
         rows=rows,tests=tests,seconds=time.monotonic()-start,checkpoint=digest(dest),
         model=digest(root.parent/"accel20/results/model.json")))


if __name__=="__main__":
    check(os.getenv("CODEX_HOOK")=="0" and os.getenv("CUDA_VISIBLE_DEVICES")=="-1" and __debug__,"CPU")
    train(Path(sys.argv[1]),sys.argv[2])
