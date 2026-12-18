"""Unseen Go2 panels: decide before physics, then score complete schedules across new PPO orders."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
import time
import hashlib

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
import torch as t
from tools import rf_gain_rules as rules, rf_gain_labels as lab, rf_world_rank as rank
from tools.rf_world_state import DEV,TEST,STARTS,check,load,digest,save,key
from tools.rf_gain_queue import tasks


def model_at(root):
    model=load(root/"models/gain.json")
    plan=lab.check_inputs(root)
    check(model["design"]==digest(root/"design.json") and model["rules"]==digest(rules.__file__) and
          model["dev"]==list(DEV) and model["orders"]==plan["fit_orders"] and
          model["labels"]==digest(root/"labels.json") and model["source"]==digest(ROOT/"tools/rf_gain_fit.py"),
          "predictor identity")
    return model


def lookup(m):
    i=t.where((rules.SETS[:,t.where(m)[0]].sum(1)==4))[0]
    check(i.numel()==1,"candidate identity")
    return int(i[0])


def predict_exchanges(data,scores,weights,home,pairs):
    """Condition only on previously executed base selections when scoring a hypothetical exchange."""
    _,point,latent,prior=data
    hist=t.zeros(latent.shape[-1],dtype=t.double)
    out=[]
    for j in range(32):
        for tick,a,b,c,d in pairs:
            if j!=tick:continue
            gain=rules.all_scores(point[j],latent[j],hist,weights["q"]["joint"])[:,0]
            m=home[j]
            aa=m.clone();aa[a]=False;aa[b]=True
            bb=m.clone();bb[c]=False;bb[d]=True
            ab=aa.clone();ab[c]=False;ab[d]=True
            idx=lookup(m)
            v={k:[float(x[j,b]-x[j,a]),float(x[j,d]-x[j,c])] for k,x in {**prior,**scores}.items()}
            v["additive"]=[float((point[j,add]-point[j,drop])@weights["q"]["additive"][:,0]/4)
                            for drop,add in ((a,b),(c,d))]
            v["joint"]=[float(gain[lookup(x)]-gain[idx]) for x in (aa,bb)]
            out.append(dict(pair=[j,a,b,c,d],marginal=v,joint_two=float(gain[lookup(ab)]-gain[idx])))
        hist=rules.DECAY*hist+(1-rules.DECAY)*latent[j,home[j]].mean(0)
    return out


def choose_window(z,nets,old,params,seed,u,p,start,axis):
    stamp=time.perf_counter()
    before=rank.prior(z)
    data=rules.inputs(before,nets,old,axis)
    masks,scores,backs=rules.choose(data,params,axis)
    elapsed=time.perf_counter()-stamp
    # Replace all future rows with zeros at an interior cut: the complete prefix must be unchanged.
    cut=13
    prefix={k:v.clone() for k,v in before.items()}
    for v in prefix.values():v[cut:]=0
    check_masks,_,_=rules.choose(rules.inputs(prefix,nets,old,axis),params,axis)
    check(all(t.equal(v[:cut],check_masks[k][:cut]) for k,v in masks.items()),"future leak")
    masks.update(lab.randoms(seed,u,p,start))
    gen=t.Generator().manual_seed(989822+seed*100000+u*100+p*7+start)
    order=t.stack([t.randperm(16,generator=gen) for _ in range(32)])
    masks["shuffled"]=masks["joint"].gather(1,order)
    pairs,_=lab.factorial(masks["rnd0"],seed,u,p,start)
    predictions=predict_exchanges(data,scores,params,masks["rnd0"],pairs)
    names=list(masks)
    # Offline totals of decisions made on the prefix. The scheduler never reads these totals.
    full=rules.set_parts(data[1],data[2],t.stack(list(masks.values())))
    pred=((full-full[names.index("rnd0")])@params["q"]["joint"][:,0]).tolist()
    return masks,dict(swap=predictions,fallback=backs,score_s=elapsed,prefix_check=cut,
                      predicted_gain=dict(zip(names,pred)))


def score(root,seed,u,p):
    lab.st.bind()
    design=load(root/"design.json")
    check((seed,u,p) in tasks("score") and seed in TEST,"not a test seed")
    name=key(seed,u,p)
    check(load(root/"collect.json")["records"][name]==digest(root/"receipts"/(name+".json")),"receipt")
    model=model_at(root)
    old=rank.validate_model(root.parent/"worlds18")
    nets=lab.st.networks(root,seed,u)
    panel=lab.read(root,seed,u,p)
    started=time.monotonic()
    entries=[]
    for i,start in enumerate(STARTS):
        z=lab.block(panel,i)
        for axis,ref in lab.AXES.items():
            masks,extra=choose_window(z,nets,old,rules.decode(model,axis),seed,u,p,start,axis)
            orders=lab.evaluate(nets,z,lab.block(panel,(i+1)%5),u,start,axis,ref,masks,
                                design["test_orders"],second=True)
            entries.append(dict(start=start,axis=axis,orders=orders,whole={k:lab.pack(v) for k,v in masks.items()},
                                **extra))
            print(name,start,axis,round(time.monotonic()-started,3),flush=True)
    save(root/"score"/(name+".json"),dict(seed=seed,update=u,panel=p,source=digest(__file__),
         receipt=digest(root/"receipts"/(name+".json")),design=digest(root/"design.json"),
         model=digest(root/"models/gain.json"),blocks=entries,seconds=time.monotonic()-started))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("case",nargs=3,type=int)
    args=cli.parse_args()
    score(args.root,*args.case)
