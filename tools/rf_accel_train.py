"""Real PPO on private world masks. Keep untouched behavior trainer and E12 paths separate."""
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json
import os
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
import torch as t
from tools import rf_behavior_train as base,rf_behavior_audit as audit,rf_accel_world as world
from tools.rf_world_state import check,digest,save,load
from robofidelity import accel_solver,behavior


def prepare(m):
    return (t.tensor(m["columns"],device="cuda",dtype=t.int64),
            *(t.tensor(m[k],device="cuda",dtype=t.float32) for k in ("mean","sd","beta","intercept")))


def predict(x,weights):
    ids,mean,sd,beta,bias=weights
    z=((x.index_select(1,ids)-mean)/sd).clamp(-5,5)
    n=z.shape[1]
    return (bias+z@beta[:n]+z.square()@beta[n:])[:,0]


def scheduler(root):
    class Private(base.Scheduler):
        def __init__(self,args,model):
            super().__init__(args,model)
            self.net=self.arm in ("L_gain","L_ratio","L_probability")
            if self.net:
                h=load(root/"results/model.json")
                check(not set(h["trained"]) & set(self.seeds),"training overlap")
                self.heads=[prepare(m) for m in h["models"]]
                self.price=load(root/"results/price.json")
                self.summary=t.empty((32,self.width,5),device="cuda")
        @t.no_grad()
        def choose(self):
            original=super().choose()
            if not self.net:
                return original
            x,y,task,event,chosen,_=self.info
            view=lambda a:a.reshape(self.width,512)
            p,g,h=[view(predict(x,head)) for head in self.heads]
            p=p.clamp(0,1)
            net=p*g.clamp_min(0)-(1-p)*h.clamp_min(0)
            # Price table frozen from independent width-4096 action timings.
            # The ranking of joint velocity is private, even in a solo test.
            v=view(x[:,18])
            fast=v>v.median(dim=1,keepdim=True).values
            price=t.where(fast,self.price["fast"],self.price["slow"])
            score={"L_gain":net,"L_probability":p,"L_ratio":net/price}[self.arm]
            t._assert_async(t.isfinite(score).all(),"nonfinite marginal score")
            chosen.zero_()
            chosen.scatter_(1,t.argsort(score,dim=1,descending=True,stable=True)[:,:128],True)
            self.info=(x,y,task,event,chosen,score)
            j=(self.idx-1)%32
            self.events[:,j].copy_(score)
            avg=lambda z:(z*chosen).sum(1)/128
            self.summary[j].copy_(t.stack([avg(p),avg(net),avg(price),avg(fast.float()),
                                           avg((view(event)>0).float())],dim=1))
            return chosen.flatten()

        def finish(self,update):
            row=super().finish(update)
            if self.net:
                row["selected_mean"]=self.summary.mean(0).cpu().tolist()
            return row
    return Private


def run(root,name,spec):
    method,layout,kernel=spec["arm"],spec["layout"],spec["kernel"]
    folder=root/"run"/name
    check(layout in ("shared","serial","dense") and (method.startswith("L_") or layout=="dense"),"layout")
    check(spec["updates"] in (2,4,8,24,32) and len(set(spec["seeds"]))==len(spec["seeds"]) in (1,8),"short trial")
    check(method in ("high","coarse","L_random","L_event","L_guard","L_td","L_gain","L_probability","L_ratio"),
          "allocation")
    args=SimpleNamespace(root=root.parent/"behave18",out=folder,seeds=spec["seeds"],arm=method,
                         cohort=21,updates=spec["updates"])
    folder.mkdir(exist_ok=False)
    implementation=world.SharedStep if layout=="shared" else world.BASE
    old=base.fit.physics
    stats={}
    @contextmanager
    def physics(*a,**kw):
        with old(*a,**kw) as hooks,accel_solver.install(kernel) as counts:
            stats["kernel"]=counts
            yield hooks
    # Store the execution identity in each run.json, independent of the fixed treatment name.
    previous=base.signatures
    def signatures():
        return dict(previous(),accel=digest(__file__),backend20=digest(world.__file__),
                    variant20=digest(accel_solver.__file__),identity20=spec,
                    fitted20=digest(root/"results/model.json"),price20=digest(root/"results/price.json"))
    with patch.object(base,"signatures",signatures),patch.object(base,"Scheduler",scheduler(root)), \
         patch.object(base.device,"WorldPlant",implementation),patch.object(base.fit,"physics",physics):
        base.train(args)
    end=load(folder/"complete.json")
    meta=load(folder/"run.json")
    check(all(end[k]==digest(folder/v) for k,v in (("blocks","blocks.jsonl"),("masks","masks.bin"),("run","run.json")))
          and meta["seeds"]==args.seeds and meta["method"]==method and meta["source"]["backend"]["identity20"]==spec,
          "training binding")
    rows=audit.verify_mask(folder,meta)
    snaps={}
    check(len(rows)==args.updates and len((folder/"blocks.jsonl").read_bytes().splitlines())==args.updates,"steps")
    for s in map(str,args.seeds):
        p=folder/s
        logs=[json.loads(r) for r in (p/"progress.jsonl").read_bytes().splitlines()]
        check(len(logs)==args.updates and digest(p/"progress.jsonl")==end["logs"][s],"lane")
        for u,(r,row) in enumerate(zip(logs,rows,strict=True),1):
            check((r["update"],r["policy_decisions"],r["physics_steps"],r["feedback_steps"],r["optimizer_steps"])==
                  (u,16384*u,behavior.substeps(method,u),163840*u,32*u) and
                  row["physical_steps"]==r["physics_steps"] and row["counts"][s]==r["counts"],"clock")
            if u in (1,args.updates):
                path=p/f"update-{u:06d}.pt"
                check(digest(path)==r["checkpoint"]["sha256"]==row["checkpoint"][s],"checkpoint")
                snaps[str(path.relative_to(folder))]=digest(path)
        check(load(p/"result.json")["actor_hash"]==end["actors"][s],"actor")
    save(root/"results"/(name+".json"),dict(schema="rf.accel.ppo.1",spec=spec,proof=digest(folder/"complete.json"),
         source=digest(__file__),masks=end["masks"],actors=end["actors"],snapshots=snaps,dispatch=stats,
         per_learner_steps=rows[-1]["physical_steps"],loop_s=rows[-1]["from_loop_s"],internal_s=end["internal_s"],
         warnings=sum(v["warn_any"] for row in rows for v in row["counts"].values()),
         falls=sum(v["falls"] for row in rows for v in row["counts"].values()),scope="short PPO, no E12 claim"))
    print("verified",name,rows[-1]["from_loop_s"],stats,flush=True)


if __name__=="__main__":
    check(os.environ.get("CODEX_HOOK")=="0" and __debug__ and not os.environ.get("W61_SLOTS"),"scope")
    root=Path(sys.argv[1])
    name=sys.argv[2]
    run(root,name,load(root/"specs"/(name+".json")))
