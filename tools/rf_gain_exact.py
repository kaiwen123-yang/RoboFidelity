"""Post-hoc single-tick ceiling. All 1820 sets, fixed other ticks, six independent PPO orders."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools.rf_world_state import load,save,check,digest,key,STARTS

# Chosen by identifiers alone. No event or gain filter.
SEED=8445
PANEL=2
WINDOW=224
TICK=15
CASES=(128,448)
SHARDS=4


def name(u,axis,j):
    return f"{u}-{axis}-{j}"


def evaluate(root,u,axis,j):
    from tools import rf_gain_labels as lab,rf_gain_score as score,rf_gain_rules as rules
    import torch as t
    lab.st.bind()
    orders=lab.check_inputs(root)["test_orders"]
    check(u in CASES and 0<=j<SHARDS and axis in lab.AXES,"unplanned")
    nets=lab.st.networks(root,SEED,u)
    data=lab.read(root,SEED,u,PANEL)
    i=STARTS.index(WINDOW)
    z=lab.block(data,i)
    probe=lab.block(data,i+1)
    base=lab.random_mask(SEED,u,PANEL,WINDOW,0)
    profiles=[{} for _ in orders]
    indices=range(j,len(rules.SETS),SHARDS)
    start=time.monotonic()
    low=lab.variant(z,axis);high=lab.variant(z,"H")
    for b,order in enumerate(orders):
        run=lab.Replay(nets,z,probe,u,WINDOW,order)
        target=run.update(lab.variant(z,lab.AXES[axis]))
        orig=run.update(lab.mix(low,high,base))
        mask=base.clone()
        for ix in indices:
            mask[TICK]=rules.SETS[ix].bool()
            a=run.update(lab.mix(low,high,mask))
            d=lab.distance(a,target)
            profiles[b][ix]=[d["relative2"],d["kl"]]
        check(all(t.equal(x,y) for x,y in zip(orig,run.update(lab.mix(low,high,base)))),"reset")
        print(name(u,axis,j),order,round(time.monotonic()-start,1),flush=True)
    # Evaluate predicted sets under the actual common prefix; future choices stay at baseline.
    model=score.model_at(root)
    previous=lab.rank.validate_model(root.parent/"worlds18")
    features=rules.inputs(lab.rank.prior(z),nets,previous,axis)
    params=rules.decode(model,axis)
    _,point,latent,prior=features
    scores=rules.point_scores(features,params)
    selected={k:score.lookup(lab.mask(v)[TICK]) for k,v in {**scores,**prior}.items()}
    hist=t.zeros(latent.shape[-1],dtype=t.double)
    for row in range(TICK):
        hist=hist*rules.DECAY+(1-rules.DECAY)*latent[row,base[row]].mean(0)
    for k in rules.JOINT:
        other=rules.fallback_for(prior,axis)[TICK] if k=="guard" else None
        chosen,_,_=rules.select(point[TICK],latent[TICK],params["q"][k],hist,other)
        selected[k]=score.lookup(chosen)
    selected["base"]=score.lookup(base[TICK])
    record=dict(seed=SEED,update=u,panel=PANEL,window=WINDOW,tick=TICK,axis=axis,shard=j,
        orders=orders,seconds=time.monotonic()-start,source=digest(__file__),model=digest(root/"models/gain.json"),
        receipt=digest(root/"receipts"/(key(SEED,u,PANEL)+".json")),home=lab.pack(base),choices=selected,
        profiles=profiles)
    save(root/"exact"/(name(u,axis,j)+".json"),record)


def run(root,workers):
    def one(args):
        label=name(*args)
        path=root/"exact"/(label+".json")
        if not path.exists():
            with (root/"logs"/("exact-"+label+".log")).open("xb") as out:
                subprocess.run([sys.executable,"-B","-u",__file__,str(root),"--job",*map(str,args)],check=True,
                               stdout=out,stderr=subprocess.STDOUT)
        check(load(path)["source"]==digest(__file__),"script drift")
        return digest(path)
    (root/"exact").mkdir(exist_ok=True)
    started=time.time()
    results={};failed=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        todo={pool.submit(one,(u,k,j)):name(u,k,j) for k in ("N","L") for u in CASES for j in range(SHARDS)}
        for task in as_completed(todo):
            label=todo[task]
            try:
                results[label]=task.result()
                print("verified",label,len(results),flush=True)
            except Exception:
                failed.append(label)
                traceback.print_exc()
    save(root/"exact.json",dict(records=results,failed=failed,start=started,end=time.time(),workers=workers,
                                design=digest(root/"design.json"),source=digest(__file__)))
    check(len(results)==16 and not failed,"exact enumeration")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--job",nargs=3)
    a=p.parse_args()
    check(__debug__ and os.environ["CUDA_VISIBLE_DEVICES"]=="-1" and os.environ["CODEX_HOOK"]=="0","CPU")
    if a.job:evaluate(a.root,int(a.job[0]),a.job[1],int(a.job[2]))
    else:run(a.root,a.workers)
