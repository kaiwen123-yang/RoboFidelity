"""Supplementary CPU-only cross-check on fresh policies. Never writes training inputs."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
import os
from pathlib import Path
import time
import subprocess
import sys
import traceback
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools import rf_world_state as st
from tools.rf_world_state import load,save,check,digest,key
from tools.rf_behavior_source import INDICES,FIELDS,HORIZON,advance
from tools.rf_behavior_review import zipfiles
from robofidelity import behavior as rule

ANCHORS=(128,384)
PANEL=1


def single(root,w,step,seed):
    import numpy as np
    import torch as t
    from tools.rf_behavior_fit import distance
    st.bind()
    name=key(seed,step,PANEL)
    dest=root/"shadow"/f"{w}-{step}"
    src=root/"run"/w/str(seed)/f"update-{step:06d}.pt"
    spec=load(dest/"design.json")
    check(digest(src)==spec["checkpoints"][str(seed)][str(step)]["checkpoint"],"changed snapshot")
    cp=t.load(src,map_location="cpu",weights_only=True)
    check(cp["seed"]==seed and cp["update"]==step and cp["protocol"]["method"]==spec["method"],"identity")
    actor,critic,aux,_=st.fx.nets()
    for k,net in (("actor",actor),("critic",critic),("aux",aux)):net.load_state_dict(cp[k])
    nets=(actor,critic,aux,cp["logstd"],cp["optimizer"])
    begin=time.time()
    with patch.object(st,"networks",lambda *_:nets),t.no_grad():
        st.collect(dest,seed,step,PANEL,False)
    raw=dest/"raw"/(name+".npz")
    with np.load(raw,allow_pickle=False) as z:
        data={k:t.from_numpy(z[k][INDICES].reshape(-1,*z[k].shape[2:])) for k in z.files if k!="time"}
    m,initial=st.fx.fresh()
    diagnostics={}
    with t.no_grad():
        x=rule.features(*(data[k] for k in ("q","v","hist","sg","held","cmd","obs","raw","mu")),
                        cp["logstd"].exp()[None].expand(320,-1))
        tr={k:t.from_numpy(advance(data,m,actor,initial,k)) for k in ("H","N","T","L","Q")}
        samples={k:v.numpy() for k,v in tr.items()}
        frozen=load(root/"models/local.json")
        for ax,ref in (("N","T"),("L","Q")):
            par=rule.parameters(frozen["models"][ax],"cpu")
            y,task,learn,event,td=rule.infer(x,par)
            real=t.stack([distance(tr[k],tr[ref]) for k in (ax,"H")],1)
            truth=t.log1p(real/par["unit"][:5]).clamp_max(8).mean(-1).reshape(-1,16,2)
            samples[ax+"_magnitude"]=real.numpy()
            samples[ax+"_task"]=task.numpy()
            samples[ax+"_pred"]=y.numpy()
            rng=t.Generator().manual_seed(seed+step*1000000)
            noise=t.rand((20,16),generator=rng)
            results={}
            for mode in rule.RULES:
                score=rule.priority(mode,*[v.view(20,16) for v in (task,learn,event,td)],t.ones(20,1),noise)
                mask=t.zeros_like(score,dtype=t.bool).scatter_(1,t.argsort(score,1,descending=True)[:,:4],True)
                check(bool((mask.sum(1)==4).all()),"quota")
                results[mode]=float(t.where(mask,truth[:,:,1],truth[:,:,0]).mean())
                samples[ax+"_"+mode+"_mask"]=mask.numpy()
            diagnostics[ax]=dict(comparison=results,first_loss=real.mean(0).tolist())
    samples["features"]=x.numpy()
    output=dest/"evidence"/(name+".npz")
    with output.open("xb") as f:np.savez_compressed(f,**samples)
    save(output.with_suffix(".json"),dict(seed=seed,update=step,wave=w,file=digest(output),source=digest(__file__),
         snapshot=digest(src),parent=digest(raw),indices=INDICES,horizon=HORIZON,fields=FIELDS,results=diagnostics,
         model=digest(root/"models/local.json"),seconds=time.time()-begin))


def run(root,w,step):
    folder=root/"run"/w
    seeds=load(folder/"run.json")["seeds"]
    check(step in ANCHORS and len(seeds)==8,"only planned snapshots")
    link=load(folder/f"forecast-{step}.json")
    desc=load(root/"design.json")["waves"][w]
    base=root/"shadow"/f"{w}-{step}"
    for k in ("raw","receipts","evidence","logs"):(base/k).mkdir(exist_ok=True,parents=True)
    if not (base/"design.json").exists():
        save(base/"design.json",dict(wave=w,method=desc["arm"],checkpoints={s:{step:{"checkpoint":link["rows"][str(s)]["checkpoint"]}} for s in seeds},
             inputs={"tools/rf_world_state.py":digest(st.__file__)},source=digest(__file__)))
    def one(s):
        log=base/"logs"/(str(s)+".txt")
        name=key(s,step,PANEL)
        receipt=base/"evidence"/(name+".json")
        if not receipt.exists():
            with log.open("xb") as f:
                subprocess.run([sys.executable,"-B","-u",__file__,str(root),"--case",w,str(step),str(s)],
                               stdout=f,stderr=subprocess.STDOUT,check=True)
        check(digest(receipt.with_suffix(".npz"))==load(receipt)["file"],"loss artifact")
    with ThreadPoolExecutor(max_workers=8) as pool:
        for f in as_completed([pool.submit(one,s) for s in seeds]):f.result()
    prefix=f"shadow/{w}-{step}/"
    files=[prefix+"design.json"]
    for s in seeds:
        k=key(s,step,PANEL)
        files.extend([prefix+"receipts/"+k+".json",prefix+"evidence/"+k+".json",prefix+"evidence/"+k+".npz"])
    zipfiles(root,files,root/"bundles"/(f"{w}-probe{step}.zip"))


def follow(root):
    done=set();failures=[]
    plan=load(root/"design.json")
    print("CPU sidecar, every 128/384 snapshot",flush=True)
    while True:
        for cp in sorted((root/"run").glob("*/forecast-*.json")):
            u=int(cp.stem.split("-")[1]);w=cp.parent.name
            if w not in plan["waves"] or u not in ANCHORS or (w,u) in done:continue
            try:load(cp)
            except json.JSONDecodeError:continue
            try:
                print(time.time(),w,u,"start",flush=True)
                run(root,w,u)
                print(time.time(),w,u,"verified",flush=True)
            except Exception:
                failures.append((w,u));traceback.print_exc()
            done.add((w,u))
        if (root.parent/"log/rfb_long.rc").is_file() or time.time()>plan["latest_planned"]+86400:break
        time.sleep(25)
    save(root/"shadow/complete.json",dict(done=sorted(done),failures=failures))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--case",nargs=3)
    a=p.parse_args()
    check(__debug__ and os.environ["CUDA_VISIBLE_DEVICES"]=="-1","no training GPU access")
    if a.case:
        w,u,s=a.case
        single(a.root,w,int(u),int(s))
    else:
        (a.root/"shadow").mkdir(exist_ok=True)
        follow(a.root)
