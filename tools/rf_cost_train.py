"""Go2 worker with private window budgets. Keep the original PPO and evaluation code."""
import hashlib
import inspect
import os
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools import rf_fuse_train as old,rf_fuse_queue as prior,rf_cost_exec as engine
from tools.rf_world_state import check,digest,load
from robofidelity import private21 as policy,shape21 as line
t=old.t


def allocator(frozen):
    class Private(old.Lean):
        def __init__(self,args,model):
            super().__init__(args,model)
            fitted=load(args.price_root/"model.json")
            check(not set(self.seeds)&set(fitted["trained"]),"allocation leak")
            self.heads=[old.prev.prepare(m) for m in fitted["models"]]
            self.cost=policy.Allocator(self.arm,frozen,"cuda",t)
            self.stats=t.empty((32,self.width,5),device="cuda")
            self.hist=[]

        @t.no_grad()
        def choose(self):
            j=self.idx%32
            check(len(self.queue)==self.width,"incomplete policies")
            x=old.behavior.features(*(t.cat(v) for v in zip(*self.queue)))
            p,g,h=[old.prev.predict(x,head).view(self.width,512) for head in self.heads]
            p=p.clamp(0,1)
            benefit=p*g.clamp_min(0)-(1-p)*h.clamp_min(0)
            chosen=self.buffer[j]
            self.stats[j].copy_(self.cost.choose(benefit,self.idx,chosen))
            self.queue.clear()
            self.idx+=1
            # The coordinator only reads clocks at whole PPO updates.
            if self.idx%self.cost.window==0:self.world_steps+=62.5*self.cost.window
            return chosen.flatten()

        def record(self,plant):
            self.hist=plant.hist

        def finish(self,update):
            check(self.idx==32*update and set(self.adv)==set(self.seeds),"receipt")
            sd=t.stack([self.adv[s] for s in self.seeds]).cpu().numpy()
            self.adv.clear()
            mask=self.buffer.cpu().numpy()
            counts=mask.sum(2)
            summary=self.stats.cpu().numpy()
            win=self.cost.window
            check(np.isfinite(sd).all() and (sd>0).all() and np.isfinite(summary).all(),"finite")
            check((counts==128*summary[:,:,0]).all() and
                  (counts.reshape(-1,win,self.width).sum(1)==128*win).all(),"private budget")
            packed=np.packbits(mask,axis=2).tobytes()
            self.file.write(packed)
            self.file.flush()
            return dict(update=update,mask=hashlib.sha256(packed).hexdigest(),quota=counts.tolist(),
                 physical_steps=int(self.world_steps*512),stats=sd[:,None].tolist(),
                 route_counts={str(k)+"/"+mode:v for (k,mode),v in self.hist.items()},
                 changed_from_gain=int((summary[:,:,0]!=summary[:,:,1]).sum()),
                 max_predicted_loss=float(summary[:,:,2].max()),mean_prediction=summary.mean((0,1)).tolist())
    return Private


def validate(root,name,spec):
    # Retain the original proofs of every clock, checkpoint, learner, optimizer
    # and log. Replace just the constant-per-tick assertion for this protocol.
    src=inspect.getsource(original_validate)
    anchor='    check((high==expected[None,:,None]).all(),"mask quota")'
    check(src.count(anchor)==1,"validation adapter drift")
    src=src.replace(anchor,'''    win=policy.POLICIES[spec["arm"]][0]
    check((high%128==0).all() and (high.reshape(steps,-1,win,8).sum(2)==win*128).all(),"window")
    check(np.array_equal(high,np.asarray([x["quota"] for x in blocks])),"tick quota")
    observed={}
    for row,counts in zip(blocks,high,strict=True):
        for k in counts.sum(1):
            key=str(k)+"/"+routes[int(k)]
            observed[key]=observed.get(key,0)+1
        check(row["route_counts"]==observed and row["max_predicted_loss"]<=policy.POLICIES[spec["arm"]][2]+1e-5,
              "execution log")''')
    ns=dict(vars(old),policy=policy,routes=routes_for(root,spec)[1])
    exec(compile(src,__file__,"exec"),ns)
    return ns["validate"](root,name,spec)


original_validate=old.validate


def routes_for(root,spec):
    grids=[load(root/"results"/(g+".json")) for g in ("grid","extension")]
    frozen=policy.verified(grids,load(root/"results/meter.json"))
    route=spec["route"]
    check(route in ("auto","dual","pack","two"),"route")
    routes={k:(v["route"] if route=="auto" or k in (0,4096) else route) for k,v in frozen.items()}
    return frozen,routes


def train(root,name,spec):
    t.set_num_threads(1)
    with prior.configure(old,spec):
        if spec["arm"] not in policy.POLICIES:
            with patch.object(old,"fuse_line",line):old.train(root,name,spec)
            return
        check(spec["layout"]=="dual" and not spec["legacy"] and spec["updates"] in (2,24,512),"private")
        frozen,routes=routes_for(root,spec)
        cls=engine.implement(root,routes)
        class Lazy(cls):
            def __init__(self,*args):
                super().__init__(*args)
                # Capture at first use. Both initialization and first-use stalls
                # count against process wall time. Do not create unused graphs.
                class Plans(dict):
                    def __missing__(plans,key):
                        k,shared=key
                        check(shared==(routes[k]=="pack"),"route cache")
                        self.prepare(k,routes[k])
                        return plans[key]
                self.plans=Plans()
        pins=old.base.signatures
        def provenance():
            return dict(pins(),private=digest(policy.__file__),engine=digest(engine.__file__),
                        cost_driver=digest(__file__),
                        cost_table=[digest(root/"results"/(g+".json")) for g in ("grid","extension","meter")])
        with patch.object(old,"Lean",allocator(frozen)),patch.object(old,"validate",validate), \
             patch.object(old,"fuse_line",line),patch.object(old.base,"signatures",provenance), \
             patch.object(old.execute,"implementation",lambda r,layout:Lazy):
            old.train(root,name,spec)


if __name__=="__main__":
    check(__debug__ and os.getenv("CODEX_HOOK")=="0" and not os.getenv("W61_SLOTS"),"worker")
    root=Path(sys.argv[1])
    name=sys.argv[2]
    train(root,name,load(root/"specs"/(name+".json")))
