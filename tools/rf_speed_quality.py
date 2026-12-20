"""Frozen-controller quality stress test on the same 36 commands, no training or retuning."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import fcntl
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import traceback
import numpy as np
import torch as t

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools import rf_quality_behavior as original, rf_world_state as st
from tools.rf_world_paths import Plant
from tools.rf_world_state import load,save,check,digest
from robofidelity import behavior

MODES=("fine","coarse","period","dynamic","protected")
ARMS=("c02-N_event","c02-high","c02-L_guard")


class Vote:
    def __init__(self,mode,head,std):
        self.mode=mode
        self.std=std
        self.trace=[]
        self.head=head
        self.history=st.fx.Evidence(36,"cpu")
        self.reward=st.fx.Rewards(36,"cpu")
        net=head["whole"]
        self.columns=net["columns"]
        self.mean,self.sd,self.beta,self.bias=[t.tensor(net[k],dtype=t.float32) for k in ("mean","sd","beta","intercept")]
        self.limit=head["thresholds"]["learn"][head["selected"]]

    def choose(self,j,mu,obs,q,v,cmd,alive):
        if self.mode in ("fine","coarse","period"):
            high=self.mode=="fine" or self.mode=="period" and j%4==0
            ratio=None
        else:
            f=behavior.features(q,v,self.history.hist.transpose(0,1),self.history.last,self.reward.held,cmd,
                                obs,mu,mu,self.std.expand_as(mu))
            z=((f[:,self.columns]-self.mean)/self.sd).clamp(-5,5)
            n=len(self.columns)
            y=(self.bias+z@self.beta[:n]+z.square()@self.beta[n:])[:,0]
            selected=y>=self.limit
            if self.mode=="protected":selected|=(f[:,0]>0)|(f[:,1]>0)
            ratio=float(selected[t.as_tensor(alive)].float().mean())
            if self.mode=="protected":ratio=min(15/16,max(1/16,ratio))
            high=ratio>=((13*j)%32+.5)/32
        self.trace.append([int(alive.sum()),int(high),ratio])
        return 10 if high else 5

    def record(self,forces,xy,cmd,done):
        stopped=cmd[:,0]==0
        _,_,sw,_=self.history.read(t.from_numpy(forces),~stopped)
        self.reward.compute(stopped,t.from_numpy(xy),sw,t.as_tensor(done))


def evaluator(vote):
    # Bind only command-level integration count and the pre-solve decision. Keep the scorer intact.
    code=inspect.getsource(original.evaluate)
    def change(a,b):
        nonlocal code
        check(code.count(a)==1,"source binding")
        code=code.replace(a,b)
    change("        act=actor(obs).tanh()", """        mu=actor(obs)
        act=mu.tanh()
        steps=_vote.choose(j,mu,obs,q,v,cmd[j],first==600)
        m.opt.timestep=.002/steps
        forces=np.zeros((10,n,4),dtype="f4")""")
    change("st.mj.mj_step(m,d,nstep=10)","st.mj.mj_step(m,d,nstep=steps)")
    change("                if need:fz[10*j+h,i]=st.fx.force(m,d,robot.feet)",
           """                if need or _vote.mode in ("dynamic","protected"):
                    forces[h,i]=st.fx.force(m,d,robot.feet)
                if need:fz[10*j+h,i]=forces[h,i]""")
    change("        last=act","""        _vote.record(forces,xy[j*10:j*10+10],cmd[j],first<600)
        last=act""")
    ns=dict(vars(original),_vote=vote)
    exec(compile(code,"<rf-go2-clock-switch>","exec"),ns)
    return ns["evaluate"]


def one(work,arm,seed,mode):
    st.bind()
    root=work.parent/"behave18"
    f=work/"quality"/f"{arm}-{seed}-{mode}.json"
    if not f.exists():
        source=root/"run"/arm/str(seed)/"update-000512.pt"
        h=load(root/"records"/(arm+".json"))["learners"][str(seed)]["checkpoints"]["512"]["checkpoint"]
        check(digest(source)==h,"policy changed")
        ck=t.load(source,map_location="cpu",weights_only=True)
        check(ck["protocol"]["method"]==arm[4:] and ck["seed"]==seed and ck["update"]==512,"identity")
        actor=st.fx.nets()[0]
        actor.load_state_dict(ck["actor"])
        actor.eval()
        votes=Vote(mode,load(work/"budget/heads.json")["heads"]["L384"],ck["logstd"].exp())
        data=evaluator(votes)(actor,Plant())
        check(len(votes.trace)==600 or max(data["first"])==len(votes.trace)-1,"full length")
        data.update(arm=arm,seed=seed,mode=mode,snapshot=h,source=digest(__file__),choice=votes.trace,
                    substeps=sum(n*(50+50*k) for n,k,_ in votes.trace),
                    actions=sum(n for n,k,_ in votes.trace))
        if mode=="fine" and arm=="c02-N_event" and seed in (941010,941015):
            ref=load(work.parent/"audit20/support"/f"{arm}-{seed}.json")["scores"]
            check(all(data[k]==ref[k] for k in ("flags","reason","first","trace")),"fixed H legacy mismatch")
            data["prior_trace_match"]=True
        save(f,data)
    data=load(f)
    check(data["source"]==digest(__file__) and data["mode"]==mode and data["arm"]==arm,"identity")
    return data


def run(root):
    folder=root/"quality"
    folder.mkdir(exist_ok=True)
    guard=(folder/"owner.lock").open("a")
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    jobs=[(w,s,m) for s in (941010,941015,941009,941011,941012,941013,941014,941016) for w in ARMS for m in MODES]
    spec=dict(arms=list(ARMS),modes=list(MODES),seeds=list(range(941009,941017)),commands=36,steps=600,
              head=digest(root/"budget/heads.json"),source=digest(__file__),evaluation=digest(original.__file__),
              target="CPU simulation sensitivity at fixed weights. Same post-restart gates; no new performance claim.")
    plan=folder/"plan.json"
    if not plan.exists():save(plan,spec)
    check(load(plan)==spec,"registration")
    records={};failed=[]
    with ProcessPoolExecutor(max_workers=8) as pool:
        queue={pool.submit(one,root,*j):j for j in jobs}
        for task in as_completed(queue):
            j=queue[task]
            try:
                row=task.result()
                records[j]=row
                print("ok",len(records),*j,row["success"],row["fall"],row["substeps"],flush=True)
            except Exception:
                failed.append(j)
                traceback.print_exc()
    paired=[]
    for arm,s,mode in jobs:
        ref=records.get((arm,s,"fine"))
        r=records.get((arm,s,mode))
        if ref is None or r is None:continue
        check(r["ids"]==ref["ids"] and r["stops"]==ref["stops"],"panels")
        a,b=[np.asarray(v["flags"],bool) for v in (ref,r)]
        paired.append(dict(arm=arm,seed=s,mode=mode,success=r["success"],fall=r["fall"],limits=r["limit"],
            gain=int((b.all(1)&~a.all(1)).sum()),loss=int((a.all(1)&~b.all(1)).sum()),
            new_falls=sum((x&1)>0 and (y&1)==0 for x,y in zip(r["reason"],ref["reason"])),
            changed=np.count_nonzero(a!=b,axis=0).tolist(),trace=r["trace"],
            work=r["substeps"],actions=r["actions"],fine_pct=100*(r["substeps"]/r["actions"]/50-1)))
    result=dict(plan=spec,complete=len(records),failed=failed,matched=paired,
                replayed=sum(int(v.get("prior_trace_match",False)) for v in records.values()))
    save(root/"results/quality.json",result)
    print("closed",len(records),"failures",failed,flush=True)
    check(not failed,"inspect failed jobs")


if __name__=="__main__":
    check(os.environ.get("CODEX_HOOK")=="0" and os.environ.get("CUDA_VISIBLE_DEVICES")=="-1","CPU")
    run(Path(sys.argv[1]).resolve())
