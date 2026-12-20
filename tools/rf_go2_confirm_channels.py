"""Independent command schedule and three noise streams for the first 104 screened policies."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
import time
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools import rf_policy_rollout as r
from tools.rf_world_state import load,digest,check,save
from tools.rf_go2_alert import publish

SCHEDULE=921705
NOISE=(71051,71052,71053)
MODES=("sample_front","sample_rest","motor","feedback")


def matched(first):
    chosen=[]
    for w,d in sorted(first.items()):
        v=d["seeds"]
        cases=sorted(int(s) for s,x in v.items() if x["det"]>0)
        controls=sorted(int(s) for s,x in v.items() if x["det"]==0)
        for s in cases:
            c=min(controls,key=lambda a:((a-s)%8,a))
            controls.remove(c)
            chosen.append((w,s,c))
    check(len(first)==13 and len(chosen)==14,"first block selection")
    return chosen


def one(root,job):
    import collect as fx
    t=fx.torch
    w,s,mode,noise=job
    out=root/"audit20/replication"
    path=out/f"{w}-{s}-{mode}-{noise}.json"
    src=root/"behave18/run"/w/str(s)/"update-000512.pt"
    ck=load(root/"behave18/records"/(w+".json"))["learners"][str(s)]["checkpoints"]["512"]["checkpoint"]
    check(digest(src)==ck,"actor changed")
    if not path.exists():
        r.fx,r.np,r.mj,r.torch=fx,fx.np,fx.mj,t
        r.cfg,_=r.inputs(ROOT/"assets/go2")
        r.schedules=fx.draw(t.arange(32),t.ones(32,dtype=t.long),SCHEDULE)
        cp=t.load(src,map_location="cpu",weights_only=True)
        check(cp["seed"]==s and cp["update"]==512,"policy identity")
        net=fx.nets()[0]
        net.load_state_dict(cp["actor"])
        r.networks={w:(net.eval(),cp["logstd"].exp())}
        v=r.execute((w,mode,noise))
        v.update(train_seed=s,checkpoint=ck,plan=digest(out/"channel-replication-plan.json"))
        save(path,v)
    v=load(path)
    check(v["checkpoint"]==ck and (v["name"],v["train_seed"],v["rule"],v["seed"])==job and
          v["plan"]==digest(out/"channel-replication-plan.json") and len(v["bits"])==32 and
          v["fell"]==sum(bool(c&3) for c in v["bits"]),"results identity")
    return v


def deliver(path):
    receipt=path.with_suffix(".verified")
    if receipt.exists():
        check(load(receipt)["sha256"]==digest(path),"delivery mismatch")
        return
    while True:
        try:proof=publish(path)
        except Exception as exc:
            print("pending",type(exc).__name__,flush=True)
            time.sleep(120)
            continue
        save(receipt,proof)
        return


def run(root,folder):
    first=root/"audit20/channels-first.json"
    pairs=matched(load(first))
    targets=[(w,q) for w,s,c in pairs for q in (s,c)]
    jobs=[(w,s,m,n) for w,s in targets for m,n in
          [("det",None),*[(m,n) for n in NOISE for m in MODES]]]
    check(len(jobs)==len(set(jobs))==364,"duplicate")
    plan=folder/"channel-replication-plan.json"
    d=dict(schedule=SCHEDULE,source=digest(__file__),runner=digest(r.__file__),basis=digest(first),pairs=pairs,
           modes=MODES,noise=NOISE,n=len(jobs),description="first block det fall vs next unused same-method zero-fall seed",
           primary="within policy, compare motor vs feedback fall counts averaged over three streams",
           caution="outcome-selected cases, repeated commands and noise are not new training seeds")
    if not plan.exists():save(plan,d)
    check(load(plan)==json.loads(json.dumps(d)),"registration")
    deliver(plan)
    done={};fail={};pos=0
    with ProcessPoolExecutor(max_workers=12) as pool:
        pending={}
        while len(done)<len(jobs):
            # Leave room for the GPU owner and its eight CPU probes.
            old=(root/"audit20/channels/channels.json").exists()
            probes=any(not (root/"behave18/checks"/(f.parent.name+"-probe"+f.stem.split("-")[1]+".json")).exists()
                       for f in (root/"behave18/run").glob("*/forecast-*.json") if f.stem in ("forecast-128","forecast-384"))
            width=12 if old else (1 if probes else 6)
            while len(pending)<width and pos<len(jobs):
                task=jobs[pos];pos+=1
                pending[pool.submit(one,root,task)]=task
            if not pending:raise ValueError("incomplete queue")
            ready,_=wait(pending,return_when=FIRST_COMPLETED)
            for f in ready:
                task=pending.pop(f)
                try:done[task]=f.result()
                except Exception as err:
                    print("failed",task,type(err).__name__,str(err)[:140],flush=True)
                    if task in fail:raise
                    fail[task]=1
                    pending[pool.submit(one,root,task)]=task
                    continue
                print(time.time(),"done",len(done),task,done[task]["fell"],flush=True)
    metric=[]
    for w,s in targets:
        row=done[w,s,"det",None]
        for n in NOISE:
            group=[done[w,s,m,n] for m in MODES]
            check(len({z["noise_sha256"] for z in group})==1 and
                  all(z["initial_obs"]==row["initial_obs"] for z in group),"mismatched initial conditions")
        metric.append(dict(wave=w,seed=s,det=row["fell"],**{m:[done[w,s,m,n]["fell"] for n in NOISE] for m in MODES}))
    out=folder/"channel-replication.json"
    if not out.exists():save(out,dict(design=load(plan),summary=metric,records=[done[j] for j in jobs]))
    check(load(out)["records"]==[done[j] for j in jobs],"receipt")
    deliver(out)
    print("complete",digest(out),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    root=p.parse_args().root
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="-1" and os.getenv("CODEX_HOOK")=="0","cpu")
    folder=root/"audit20/replication"
    folder.mkdir(exist_ok=True)
    with (folder/"writer.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(root,folder)
