"""Fresh 32-action branches. Re-evaluate a schedule on its own evolving observations."""
import argparse
import inspect
from pathlib import Path
import sys
import textwrap
import time
import numpy as np
import torch as t

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools import rf_world_paths as old
from tools import rf_gain_rules as rules, rf_gain_labels as lab, rf_gain_score as score
from tools.rf_world_state import check,load,digest,save,key,STARTS
from tools.rf_gain_queue import tasks

CLOSED=("rnd0",*lab.BASIC,*rules.RULES,"shuffled")
WINDOWS={2:(64,224),3:(160,288,352)}


def rollout_engine():
    # The verified physical trajectory generator remains unchanged. Replace only
    # the ranker binding and instrument allocation time before each solve.
    src=textwrap.dedent(inspect.getsource(old.Plant.rollout))
    a=src.index("        if rule in st.PHYSICS:")
    b=src.index("        chosen.append(flags)",a)
    segment=src[a:b]
    j=segment.index("            scores=rank.predict(")
    k=segment.index("        if rule in RULES:")
    segment=segment[:j]+"            flags=model.choose(history,rule,j)\n"+segment[k:]
    segment="        decision_start=timer()\n"+segment+"        model.elapsed+=timer()-decision_start\n"
    ctx=dict(vars(old),RULES=CLOSED,timer=time.perf_counter)
    exec(compile(src[:a]+segment+src[b:],"<rf-gain-closed>","exec"),ctx)
    return ctx["rollout"]


class Online:
    def __init__(self,params,nets,previous,axis,seed,u,p,start):
        self.params=params
        self.nets=nets
        self.previous=previous
        self.axis=axis
        self.elapsed=0.
        self.history=None
        self.fallback=0
        self.gen=t.Generator().manual_seed(989822+seed*100000+u*100+p*7+start)

    def choose(self,history,rule,j):
        if rule in lab.BASIC:
            return lab.mask(lab.rank.predict(history,self.nets,self.previous,self.axis)[rule])[j]
        data=rules.inputs(history,self.nets,self.previous,self.axis)
        if rule in rules.POINT:
            return lab.mask(rules.point_scores(data,self.params)[rule])[j]
        _,point,latent,prior=data
        alternative=rules.fallback_for(prior,self.axis)[j] if rule=="guard" else None
        weights=self.params["q"]["joint" if rule=="shuffled" else rule]
        flags,h,back=rules.select(point[j],latent[j],weights,self.history,alternative)
        if rule=="shuffled":
            flags=flags[t.randperm(16,generator=self.gen)]
            prev=self.history if self.history is not None else t.zeros_like(h)
            h=rules.DECAY*prev+(1-rules.DECAY)*latent[j,flags].mean(0)
        self.history=h
        self.fallback+=int(back)
        return flags


def run(root,seed,u,p):
    lab.st.bind()
    check((seed,u,p) in tasks("closed"),"wrong trajectory")
    name=key(seed,u,p)
    plan=load(root/"design.json")
    model=score.model_at(root)
    previous=lab.rank.validate_model(root.parent/"worlds18")
    engine=rollout_engine()
    nets=lab.st.networks(root,seed,u)
    a=lab.read(root,seed,u,p)
    with np.load(root/"raw"/(name+".npz"),allow_pickle=False) as data: states=data["state"]
    started=time.monotonic()
    robot=old.Plant()
    blocks=[]
    for start in WINDOWS[p]:
        i=STARTS.index(start)
        z=lab.block(a,i)
        probe=lab.block(a,(i+1)%5)
        def execute(axis,rule,params):
            chooser=Online(params,nets,previous,axis,seed,u,p,start)
            d,m=engine(robot,root,z,states[32*i],nets,chooser,seed,u,p,start,axis,rule)
            updates=[]
            for order in plan["test_orders"]:
                updater=lab.Replay(nets,d,probe,u,start,order)
                updates.append(updater.update((d["parts"],d["label"],d["term"])))
            return d,m,updates,chooser.elapsed,chooser.fallback
        high=execute("H","H",None)
        for axis,ref in lab.AXES.items():
            params=rules.decode(model,axis)
            planned,extra=score.choose_window(z,nets,previous,params,seed,u,p,start,axis)
            target=execute(ref,ref,None)
            records={}
            for label in ("high","low",*CLOSED):
                d,m,updates,elapsed,backs=high if label=="high" else execute(axis,axis if label=="low" else label,params)
                if label in CLOSED:
                    check(t.equal(planned[label][0],m[0]),"first decision drift "+label)
                    encoded=lab.pack(m)
                else: encoded=None
                costs=[]
                for value,tgt,baseline in zip(updates,target[2],high[2],strict=True):
                    diff=lab.distance(value,tgt)
                    costs.append([diff["relative2"],diff["kl"],lab.distance(value,baseline)["relative2"],diff["absolute"]])
                records[label]=dict(metrics=costs,mask=encoded,fine=int(m.sum()),seconds=elapsed,fallback=backs,
                    speed_mae=float(d["speederr"].mean()),falls=int(d["fall"].sum()),limits=int(d["bad"].sum()),
                    terminal_xy_m=float((d["x"][-1]-target[0]["x"][-1]).norm(dim=-1).mean()))
            blocks.append(dict(start=start,axis=axis,arms=records,ref_falls=int(target[0]["fall"].sum()),
                          ref_limits=int(target[0]["bad"].sum()),orders=plan["test_orders"]))
            print(name,start,axis,round(time.monotonic()-started,2),flush=True)
    save(root/"closed"/(name+".json"),dict(seed=seed,update=u,panel=p,source=digest(__file__),
         design=digest(root/"design.json"),receipt=digest(root/"receipts"/(name+".json")),
         model=digest(root/"models/gain.json"),blocks=blocks,seconds=time.monotonic()-started))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("case",nargs=3,type=int)
    args=cli.parse_args()
    run(args.root,*args.case)
