"""Supplementary six-policy replication. All predictors are locked before trajectory generation."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools.rf_world_state import check,digest,load,save,key,STARTS

SEEDS=tuple(range(8011,8017))


def networks(folder,seed,u):
    from tools import rf_world_state as st
    t=st.t
    spec=load(folder/"design.json")["checkpoints"][str(seed)]["512"]
    src=folder.parent.parent/"inputs/actors"/f"fixed-{seed}.pt"
    check(seed in SEEDS and u==512 and digest(src)==spec["checkpoint"],"policy hash")
    cp=t.load(src,map_location="cpu",weights_only=True)
    check(cp["update"]==512 and cp["seed"]==seed and cp["treatment"]=="coupled" and cp["arm"]=="keep_avg","fixed")
    actor,critic,aux,_=st.fx.nets()
    for k,net in (("actor",actor),("critic",critic),("aux",aux)):
        net.load_state_dict(cp[k])
    h=hashlib.sha256()
    for k,w in sorted(cp["actor"].items()):
        h.update(k.encode());h.update(w.contiguous().numpy().tobytes())
    states=cp["optimizer"]["state"]
    check(h.hexdigest()==spec["actor"] and len(states)==17 and
          all(int(s["step"])==32*u for s in states.values()),"checkpoint fingerprint")
    return actor,critic,aux,cp["logstd"].detach(),cp["optimizer"]


def job(root,seed):
    from tools import rf_gain_score as score,rf_gain_labels as lab,rf_gain_rules as rules
    lab.st.bind()
    model=score.model_at(root)
    prev=lab.rank.validate_model(root.parent/"worlds18")
    dest=root/"transfer"
    spec=load(dest/"design.json")
    check(spec["base"]==digest(root/"design.json") and spec["model"]==digest(root/"models/gain.json"),
          "must not refit")
    plan=load(root/"design.json")
    check(not set(spec["test_orders"])&set(plan["fit_orders"]+plan["test_orders"]),"independent orders")
    started=time.monotonic()
    u=512;p=4
    name=key(seed,u,p)
    receipt=dest/"receipts"/(name+".json")
    if not receipt.exists():
        with patch.object(lab.st,"networks",networks),lab.t.no_grad():
            lab.st.collect(dest,seed,u,p,False)
    panel=lab.read(dest,seed,u,p)
    nets=networks(dest,seed,u)
    entries=[]
    for i,start in enumerate(STARTS):
        z=lab.block(panel,i)
        for axis,ref in lab.AXES.items():
            masks,extra=score.choose_window(z,nets,prev,rules.decode(model,axis),seed,u,p,start,axis)
            rows=lab.evaluate(nets,z,lab.block(panel,(i+1)%5),u,start,axis,ref,masks,spec["test_orders"],True)
            entries.append(dict(start=start,axis=axis,orders=rows,whole={k:lab.pack(v) for k,v in masks.items()},
                                **extra))
            print(name,start,axis,round(time.monotonic()-started,1),flush=True)
    save(dest/"score"/(name+".json"),dict(seed=seed,update=u,panel=p,source=digest(__file__),
        design=digest(dest/"design.json"),model=spec["model"],receipt=digest(receipt),blocks=entries,
        seconds=time.monotonic()-started))


def batch(root):
    start=time.time()
    folder=root/"transfer"
    def one(seed):
        path=folder/"score"/(key(seed,512,4)+".json")
        if not path.exists():
            with (root/"logs"/f"transfer-{seed}.log").open("xb") as out:
                subprocess.run([sys.executable,"-B","-u",__file__,str(root),str(seed)],stdout=out,
                               stderr=subprocess.STDOUT,check=True)
        check(load(path)["source"]==digest(__file__),"different runner")
        return digest(path)
    successes={};failed=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs={pool.submit(one,s):s for s in SEEDS}
        for result in as_completed(jobs):
            s=jobs[result]
            try:
                successes[str(s)]=result.result()
                print("verified",s,len(successes),flush=True)
            except Exception:
                failed.append(s)
                traceback.print_exc()
    save(folder/"finished.json",dict(start=start,end=time.time(),workers=3,records=successes,
         failed=failed,design=digest(folder/"design.json"),source=digest(__file__)))
    check(not failed and len(successes)==6,"missing replication")
    from tools.rf_world_bundle import archive
    names=["design.json","finished.json"]
    for s in SEEDS:
        name=key(s,512,4)
        check(digest(folder/"raw"/(name+".npz"))==load(folder/"receipts"/(name+".json"))["file"],"raw hash")
        names.extend([f"raw/{name}.npz",f"receipts/{name}.json",f"score/{name}.json"])
    archive(folder,root/"bundles/gain-transfer.zip",names,True)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("root",type=Path)
    a.add_argument("seed",nargs="?",type=int,choices=SEEDS)
    args=a.parse_args()
    check(__debug__ and os.environ["CUDA_VISIBLE_DEVICES"]=="-1" and os.environ["CODEX_HOOK"]=="0","CPU")
    if args.seed:job(args.root,args.seed)
    else:batch(args.root)
