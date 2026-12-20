"""Work-limited GPU confirmation. No change to either ongoing 512-update campaign."""
import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools.rf_world_state import check,save,load,digest
from tools import rf_speed_train as job,rf_behavior_audit as audit

REPEAT=("h64","cone3","combo")
COHORTS=4
UPDATES=8
BASE=966001
ARMS=("fine","period","protected","matched","coarse")


def register(root):
    d=dict(schema="rf.speed.confirm.1",code=digest(__file__),trainer=digest(job.__file__),
           budget=digest(root/"budget/heads.json"),kernel=digest(job.speed_solver.__file__),
           first="pulse-batch",matrix={},scope="short-run engineering and identity; no formal quality result")
    for k in REPEAT:
        d["matrix"]["kernel-"+k]=dict(seeds=job.SEEDS,updates=4,arm="protected",variant=k)
    for b in range(COHORTS):
        first=("fine","period","protected","coarse") if b%2==0 else ("coarse","protected","period","fine")
        for method in (*first,"matched"):
            d["matrix"][f"r{b+1}-{method}"]=dict(seeds=list(range(BASE+b*8,BASE+(b+1)*8)),
                                                     updates=UPDATES,arm=method,variant="fixed")
    return d


def worker(root,name):
    d=load(root/"confirmation.json")
    check(register(root)==d,"source drift")
    v=d["matrix"][name]
    arm=v["arm"]
    with patch.object(job,"SEEDS",v["seeds"]):
        if arm!="matched":
            job.trial(root,name,arm,8,v["updates"],v["variant"])
            return
        source=load(root/"results"/(name.replace("matched","protected")+".json"))
        check(source["seeds"]==v["seeds"],"wrong donor")
        # Offline control: independent permutations per lane, identical counts every 32 actions.
        table=np.array(source["choices"])[:,:,1,:].copy()
        for i,s in enumerate(v["seeds"]):
            rng=np.random.default_rng(995000+s)
            for step in table:rng.shuffle(step[:,i])
        class Matched(job.Decision):
            def choose(self):
                check(len(self.pending)==self.width,"missing action")
                self.pending.clear()
                high=table[self.idx//32,self.idx%32].tolist()
                self.traces.append([[0]*self.width,high])
                self.file.write(bytes(high))
                for s,z in zip(self.seeds,high):self.count[s]+=50+50*z
                self.idx+=1
                return [bool(x) for x in high]
        with patch.object(job,"Decision",Matched),patch.object(job,"MODES",(*job.MODES,"matched")):
            job.trial(root,name,arm,8,v["updates"],v["variant"])


def compare(root,k):
    a=load(root/"results/pulse-batch.json")
    b=load(root/"results"/(k+".json"))
    n=len(b["seeds"])
    flags=dict(actors=all(a["actors"][str(s)]==b["actors"][str(s)] for s in b["seeds"]),
               choices=bool(np.array_equal(np.asarray(a["choices"])[:,:,:,:n],np.asarray(b["choices"]))))
    try:
        audit.compare(root/"run/pulse-batch",root/"run"/k,4,b["seeds"])
        flags["logs_and_checkpoint"]=True
    except (ValueError,AssertionError) as exc:
        flags.update(logs_and_checkpoint=False,first=str(exc)[:140])
    return flags


def report(root):
    results=root/"results"
    summary=dict(source=digest(__file__),registration=digest(root/"confirmation.json"),ablation={},paired=[])
    for k in ("pulse-solo",*["kernel-"+s for s in REPEAT]):
        if (results/(k+".json")).is_file():summary["ablation"][k]=compare(root,k)
    for b in range(COHORTS):
        files={m:results/f"r{b+1}-{m}.json" for m in ARMS}
        if not all(f.exists() for f in files.values()):continue
        group={m:load(f) for m,f in files.items()}
        check(group["protected"]["high"]==group["matched"]["high"],"per-policy workload")
        seeds=group["fine"]["seeds"]
        for s in seeds:
            init=[audit.ident(root/"run"/f"r{b+1}-{m}"/str(s)) for m in ARMS]
            check(all(v==init[0] for v in init),"unpaired starts")
        summary["paired"].append({k:dict(updates=r["updates"],elapsed_s=sum(r["clock_s"]),
             steady_ms=r["ms_per_update_after_warmup"],fine_pct=r["fine_pct"],substeps=r["substeps"],
             split=r["split_calls"],resets=r["reset_calls"],warnings=sum(z["warn_any"] for c in r["counts"] for z in c.values()),
             falls=sum(z["falls"] for c in r["counts"] for z in c.values())) for k,r in group.items()})
    return summary


def run(root):
    plan=register(root)
    out=root/"confirmation.json"
    if not out.exists():save(out,plan)
    check(load(out)==plan,"registration")
    print("registered",len(plan["matrix"]),digest(out),flush=True)
    while not (root/"logs/paired.rc").exists():time.sleep(12)
    check((root/"logs/paired.rc").read_text().strip()=="0","prior comparison incomplete")
    solo=compare(root,"pulse-solo")
    check(all(solo.values()) and "first" not in solo,"layout identity")
    print("solo verified",solo,flush=True)
    kernel=load(root/"results/kernel-4096.json")
    for name,v in plan["matrix"].items():
        if v["variant"]!="fixed":
            obs=kernel["summary"][v["variant"]]
            if not (obs["admissible"] and obs["median_saving_pct"]>0):
                print("rejected",name,flush=True)
                continue
        dest=root/"results"/(name+".json")
        if not dest.exists():
            check(not (root/"run"/name).exists(),"partial independent run "+name)
            print(time.time(),"start",name,flush=True)
            subprocess.run([sys.executable,"-u","-B",__file__,str(root),"--one",name],check=True)
        r=load(dest)
        check(r["seeds"]==v["seeds"] and r["mode"]==v["arm"] and r["updates"]==v["updates"],"receipt")
        if v["variant"]!="fixed":print("variant",name,compare(root,name),flush=True)
        if name.endswith("matched"):
            part=report(root)
            hold=root/"results"/(name.split("-")[0]+"-paired.json")
            if not hold.exists():save(hold,part)
            print("block",name,part["paired"][-1],flush=True)
    final=report(root)
    check(len(final["paired"])==COHORTS,"complete paired blocks")
    save(root/"results/confirmation-complete.json",final)
    print("done",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--one")
    a=p.parse_args()
    check(os.getenv("CODEX_HOOK")=="0" and __debug__ and not os.getenv("W61_SLOTS"),"scope")
    if a.one:worker(a.root,a.one)
    else:
        with (a.root/"follow.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(a.root)
