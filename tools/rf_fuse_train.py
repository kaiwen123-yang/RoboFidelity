"""Independent Go2 PPO worker. Identical training math, explicit selectors and fixed E12."""
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import hashlib
import json
import os
import sys
import numpy as np
import torch as t

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from robofidelity import fuse_line, behavior
from tools import rf_accel_train as prev,rf_fuse_exec as execute,rf_behavior_audit as audit
from tools.rf_world_state import check,digest,load,save
from p03.cmd_common import Plant

base=prev.base
wp=execute.wp


class Lean(base.Scheduler):
    """Preserve private draws and the exact decision; drop dead legacy inference and sort."""
    def __init__(self,args,model):
        super().__init__(args,model)
        if self.arm=="period":
            self.mode="H"
        if self.arm=="L_ratio":
            fitted=load(args.price_root/"model.json")
            check(not set(fitted["trained"])&set(self.seeds),"calibration overlap")
            self.heads=[prev.prepare(k) for k in fitted["models"]]
            self.price=load(args.price_root/"price.json")

    @t.no_grad()
    def choose(self):
        j=self.idx%32
        check(len(self.queue)==self.width,"missing learner")
        selected=self.buffer[j]
        if self.arm in ("high","coarse","period"):
            fine=self.arm=="high" or self.arm=="period" and j%4==0
            selected.fill_(fine)
            self.world_steps+=100 if fine else 50
        else:
            check(self.arm in ("L_ratio","L_random","L_event"),"rule")
            if j==0:
                self.noise=t.stack([t.rand((32,512),device="cuda",generator=g) for g in self.rng],1)
            score=self.noise[j]
            if self.arm!="L_random":
                x=behavior.features(*(t.cat(v) for v in zip(*self.queue)))
                view=lambda z:z.reshape(self.width,512)
                if self.arm=="L_event":
                    score=view(2*x[:,0]+x[:,1])+self.noise[j]*.001
                else:
                    p,g,h=[view(prev.predict(x,head)) for head in self.heads]
                    p=p.clamp(0,1)
                    benefit=p*g.clamp_min(0)-(1-p)*h.clamp_min(0)
                    v=view(x[:,18])
                    fast=v>v.median(dim=1,keepdim=True).values
                    score=benefit/t.where(fast,self.price["fast"],self.price["slow"])
                    t._assert_async(t.isfinite(score).all(),"invalid score")
            selected.zero_()
            selected.scatter_(1,t.argsort(score,dim=1,descending=True,stable=True)[:,:128],True)
            self.world_steps+=62.5
        self.queue.clear()
        self.idx+=1
        return selected.flatten()

    def record(self,plant):
        pass

    def finish(self,update):
        check(self.idx==update*32 and set(self.adv)==set(self.seeds),"update")
        sd=t.stack([self.adv[s] for s in self.seeds]).cpu().numpy()
        self.adv.clear()
        check(np.isfinite(sd).all() and (sd>0).all(),"advantage")
        mask=self.buffer.cpu().numpy()
        expected=np.full(32,{"high":512,"coarse":0,"period":0}.get(self.arm,128))
        if self.arm=="period":
            expected[::4]=512
        check((mask.sum(-1)==expected[:,None]).all(),"per-world assignment")
        packed=np.packbits(mask,axis=2).tobytes()
        self.file.write(packed)
        self.file.flush()
        return dict(update=update,mask=hashlib.sha256(packed).hexdigest(),quota=expected.tolist(),
                    physical_steps=int(self.world_steps*512),stats=sd[:,None].tolist())


class Period(execute.world.BASE):
    def __init__(self,n,cfg,mode):
        super().__init__(n,cfg,"H")
        self.high=self.graph
        self.tick=0
        with wp.ScopedCapture() as cap:
            for _ in range(5):
                self.mw.step(self.model,self.data)
        self.low=cap.graph

    def execute(self,actions,bias,down,selection):
        high=self.tick%4==0
        self.tick+=1
        t._assert_async((selection==high).all(),"period drift")
        self.graph=self.high if high else self.low
        self.model.opt.timestep.fill_(.0002 if high else .0004)
        return Plant.step(self,actions,bias,down)


def validate(root,name,spec):
    folder=root/"run"/name
    meta=load(folder/"run.json")
    end=load(folder/"complete.json")
    steps=spec["updates"]
    keys=sorted({1,steps,*range(64,steps+1,64)})
    seeds=spec["seeds"]
    check(meta["source"]["backend"]["fuse_spec"]==spec and meta["seeds"]==seeds
          and meta["method"]==spec["arm"] and meta["updates"]==steps,"manifest")
    check(all(digest(folder/p)==end[k] for p,k in (("run.json","run"),("blocks.jsonl","blocks"),
          ("masks.bin","masks"))),"root receipt")
    blocks=[json.loads(x) for x in (folder/"blocks.jsonl").read_bytes().splitlines()]
    masks=np.fromfile(folder/"masks.bin",dtype="u1").reshape(steps,32,len(seeds),64)
    check(len(blocks)==steps,"updates")
    high=np.unpackbits(masks,axis=-1).sum(-1).astype(int)
    quota={"high":512,"coarse":0,"period":0}.get(spec["arm"],128)
    expected=np.full(32,quota)
    if spec["arm"]=="period":expected[::4]=512
    check((high==expected[None,:,None]).all(),"mask quota")
    unit=(32*512+int(expected.sum()))*50
    for u,(row,bits) in enumerate(zip(blocks,masks,strict=True),1):
        check(u==row["update"] and row["physical_steps"]==u*unit and
              hashlib.sha256(bits.tobytes()).hexdigest()==row["mask"],"integrations")
    learners={}
    for s in map(str,seeds):
        p=folder/s
        start=load(p/"start.json")
        logs=[json.loads(x) for x in (p/"progress.jsonl").read_bytes().splitlines()]
        check(len(logs)==steps and end["logs"][s]==digest(p/"progress.jsonl"),"lane")
        snaps={}
        for u,(row,block) in enumerate(zip(logs,blocks,strict=True),1):
            check((row["update"],row["policy_decisions"],row["feedback_steps"],row["optimizer_steps"],
                   row["physics_steps"])==(u,16384*u,163840*u,32*u,unit*u) and row["counts"]==block["counts"][s]
                  and all(np.isfinite(row[k]) for k in audit.FIELDS),"clocks")
            if u not in keys:continue
            h=digest(p/f"update-{u:06d}.pt")
            check(h==row["checkpoint"]["sha256"]==block["checkpoint"][s],"checkpoint")
            cp=audit.checkpoint(p,u)
            check(cp["seed"]==int(s) and cp["update"]==u and cp["protocol"]==start["protocol"]
                  and cp["protocol"]["method"]==spec["arm"] and cp["protocol"]["updates"]==steps
                  and cp["initial_sha256"]==start["initial_sha256"] and cp["schedule_sha256"]==start["schedule_sha256"],
                  "identity")
            opt=cp["optimizer"]["state"]
            check(len(opt)==17 and all(int(x["step"])==32*u for x in opt.values()),"Adam")
            actor=hashlib.sha256()
            for k,v in sorted(cp["actor"].items()):
                check(bool(t.isfinite(v).all()),"nonfinite actor")
                actor.update(k.encode())
                actor.update(v.contiguous().numpy().tobytes())
            snaps[str(u)]=dict(actor=actor.hexdigest(),checkpoint=h)
        check(snaps[str(steps)]["actor"]==end["actors"][s]==load(p/"result.json")["actor_hash"],"actor")
        learners[s]=dict(init=audit.ident(p),checkpoints=snaps,counts=logs[-1]["totals"])
    return dict(spec=spec,seeds=seeds,method=spec["arm"],learners=learners,
        source=digest(__file__),proof=digest(folder/"complete.json"),masks=end["masks"],
        loop_s=blocks[-1]["from_loop_s"],internal_s=end["internal_s"],steps_all=steps*unit*len(seeds),
        clock_checks=end["clocks"],peak_mib=end["peak_mib"],resets=end["fuse_resets"],solver=end["solver"],
        warnings=sum(row["counts"]["warn_any"] for row in learners.values()),
        falls=sum(row["counts"]["falls"] for row in learners.values()))


def train(root,name,spec):
    folder=root/"run"/name
    folder.mkdir(exist_ok=False)
    check(spec["kernel"] in fuse_line.MODES and spec["updates"] in (2,4,8,24,512) and
          len(set(spec["seeds"]))==len(spec["seeds"]) in (1,8),"task")
    method=spec["arm"]
    if method in ("high","period","coarse"):
        check(spec["layout"]=={"high":"fine","period":"period","coarse":"low"}[method],"fixed identity")
    else:
        check(method.startswith("L_") and spec["layout"] in ("serial","shared","pack","rotate","dual","two"),
              "mixture")
    args=SimpleNamespace(root=root.parent/"behave18",out=folder,seeds=spec["seeds"],arm=method,
                         cohort=22,updates=spec["updates"],price_root=root.parent/"accel20/results")
    impl=Period if method=="period" else execute.implementation(root,spec["layout"])
    original=base.fit.physics
    pins=base.signatures
    stats={"fuse_resets":0}
    class Measured(impl):
        def reset(self,mask):
            stats["fuse_resets"]+=1
            return super().reset(mask)
    def provenance():
        return dict(pins(),fuse_spec=spec,fuse_source=digest(__file__),line=digest(fuse_line.__file__),
                    route=digest(execute.__file__),binary=digest(root/"lib/pack.so"),
                    gain=digest(args.price_root/"model.json"),price=digest(args.price_root/"price.json"))
    @contextmanager
    def physics(*args,**kw):
        with original(*args,**kw) as hooks,fuse_line.install(spec["kernel"]) as details:
            stats["solver"]=details
            yield hooks
    save_old=base.save
    def receipt(path,data):
        if path==folder/"complete.json":data.update(stats)
        save_old(path,data)
    scheduler=prev.scheduler(root.parent/"accel20") if spec["legacy"] else Lean
    with patch.object(base,"signatures",provenance),patch.object(base,"Scheduler",scheduler), \
         patch.object(base.device,"WorldPlant",Measured),patch.object(base,"save",receipt), \
         patch.object(base,"FIELDS",base.FIELDS if spec["legacy"] else ("adv_sd",)), \
         patch.object(base.fit,"physics",physics):
        base.train(args)
    report=validate(root,name,spec)
    save(root/"records"/(name+".json"),report)
    print("verified",name,report["steps_all"],report["loop_s"],report["warnings"],flush=True)


if __name__=="__main__":
    check(__debug__ and os.environ.get("CODEX_HOOK")=="0" and not os.getenv("W61_SLOTS"),"isolated")
    root=Path(sys.argv[1])
    name=sys.argv[2]
    t.set_num_threads(1)
    if sys.argv[3]=="train":
        train(root,name,load(root/"specs"/(name+".json")))
    else:
        from tools.rf_joint_train import evaluate
        evaluate(root,name,int(sys.argv[3]))
