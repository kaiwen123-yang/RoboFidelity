"""Separate small-world transfer check. No learning on held-out GPU policies."""
import os
from pathlib import Path
import sys
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools import rf_blend_train as worker
from tools.rf_world_state import check,load,digest
from robofidelity import order21 as study
p=worker.prior
t=p.t


def choose(features,net,noise,model):
    # Always rank within each permanent policy. Even the empirical rank feature
    # must not depend on which other clients occupy the current machine.
    width,n=noise.shape
    check(features.shape==(width*n,39) and net.shape==noise.shape,"selector")
    x=features.view(width,n,39)
    order=t.argsort(net,dim=1,descending=True,stable=True)
    rank=t.argsort(order,dim=1,stable=True).float()/(n-1)
    z=t.stack((net,rank,x[:,:,0],x[:,:,1],x[:,:,3],x[:,:,10],1-x[:,:,17],
               x[:,:,18],x[:,:,21],x[:,:,26]),2)
    mu,sd,bias,w=model
    y=bias+((z-mu)/sd).clamp(-4,4)@w
    t._assert_async(t.isfinite(y).all(),"response")
    allowed=(y[:,:,0]>0)&(y[:,:,1]>=0)&(y[:,:,2]<=0)&(y[:,:,3]<=0)
    # All admitted scores >=2. Other spots are still filled by private draws.
    return t.where(allowed,2+y[:,:,1],noise),allowed.sum(1).clamp(max=n//4)


def run(root,name,spec):
    if spec["arm"]!="L_safe":return worker.train(root,name,spec)
    data=load(root/"results/order-model.json")
    check(data["seeds"]==list(study.DEV) and data["features"]==list(study.FEATURES)
          and not set(spec["seeds"])&set(study.SEEDS),"transfer")
    original=p.scheduler
    def scheduler(frozen,config):
        class Guard(original(frozen,config)):
            def __init__(self,*args):
                super().__init__(*args)
                self.response=[t.tensor(data[k],dtype=t.float32,device="cuda") for k in ("mu","sd","bias","matrix")]
                self.accepted=t.zeros((),dtype=t.long,device="cuda")
            @t.no_grad()
            def choose(self):
                j=self.idx%32
                check(len(self.queue)==self.width,"cohort")
                if j==0:self.noise=t.stack([t.rand((32,512),device="cuda",generator=g) for g in self.rng],1)
                x=p.old.behavior.features(*(t.cat(v) for v in zip(*self.queue)))
                q,g,h=[p.old.prev.predict(x,k).view(self.width,512) for k in self.heads]
                q=q.clamp(0,1)
                score,accepted=choose(x,q*g.clamp_min(0)-(1-q)*h.clamp_min(0),self.noise[j],self.response)
                self.accepted.add_(accepted.sum())
                flags=self.buffer[j]
                self.stats[j].copy_(self.cost.choose(score,self.idx,flags))
                self.queue.clear()
                self.world_steps+=62.5
                self.idx+=1
                return flags.flatten()
            def finish(self,u):
                return dict(super().finish(u),safe_accepted=int(self.accepted.item()),
                            fit=digest(root/"results/order-model.json"))
        return Guard
    with patch.dict(p.policy.POLICIES,{"L_safe":(1,0.,0.)}),patch.object(p,"scheduler",scheduler):
        worker.train(root,name,spec)


if __name__=="__main__":
    check(__debug__ and os.getenv("CODEX_HOOK")=="0","isolated")
    root=Path(sys.argv[1])
    run(root,sys.argv[2],load(root/"specs"/(sys.argv[2]+".json")))
