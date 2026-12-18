"""Panel 5: probe susceptibility at saved checkpoints, without reading future outcomes."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import hashlib
import inspect
import json
import os
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools import rf_world_state as st
from tools.rf_world_state import check,digest,load,save,SEEDS
from robofidelity.stages import REUSE,ORDER

STEPS=(128,256,384,448)
PANEL=5
ARMS=(*REUSE,*ORDER)


def tag(arm,s,u):
    return f"{arm}-{s}-{u}"


def manifest(root):
    spec=load(root/"design.json")
    for f,h in spec["inputs"].items():check(digest(ROOT/f)==h,"source "+f)
    check(spec["methods"]==list(ARMS) and spec["updates"]==list(STEPS) and
          spec["panel"]==PANEL and spec["seeds"]==list(SEEDS),"cohort")
    return spec


def checkpoint(root,arm,s,u):
    return root.parent/("six" if arm in REUSE else "stages18")/"full"/arm/str(s)/f"update-{u:06d}.pt"


def networks(root,arm,s,u):
    t=st.t
    data=load(root/"design.json")["models"][tag(arm,s,u)]
    path=checkpoint(root,arm,s,u)
    check(digest(path)==data["checkpoint"],"checkpoint")
    cp=t.load(path,map_location="cpu",weights_only=True)
    check(cp["seed"]==s and cp["update"]==u and cp["protocol"]["method"]==arm and
          cp["treatment"]=="coupled" and cp["arm"]=="keep_avg","training identity")
    actor,critic,aux,_=st.fx.nets()
    h=hashlib.sha256()
    for k,w in sorted(cp["actor"].items()):
        h.update(k.encode());h.update(w.contiguous().numpy().tobytes())
    check(h.hexdigest()==data["actor"],"actor identity")
    bundle=hashlib.sha256()
    def absorb(x):
        if isinstance(x,dict):
            for key in sorted(x):bundle.update(str(key).encode());absorb(x[key])
        elif isinstance(x,t.Tensor):bundle.update(x.contiguous().numpy().tobytes())
        else:bundle.update(repr(x).encode())
    for name,net in (("actor",actor),("critic",critic),("aux",aux)):
        net.load_state_dict(cp[name]);absorb(cp[name])
    absorb(cp["optimizer"]);absorb(cp["logstd"])
    states=cp["optimizer"]["state"]
    check(len(states)==17 and all(int(x["step"])==u*32 for x in states.values()),"optimizer")
    return (actor,critic,aux,cp["logstd"].detach(),cp["optimizer"]),bundle.hexdigest()


def capture(root,arm,s,u,trial=False):
    st.bind()
    cfg=manifest(root)
    name=tag(arm,s,u)
    nets,fingerprint=networks(root,arm,s,u)
    # Re-use the exact physics, controller, reset, state saving and clock checks.
    # Only restrict branches to the two used by all historical schedules.
    code=inspect.getsource(st.collect)
    for a,b in [('("L","F","Q","N","T","H")','("L","H")'),
                ('plan_spec["checkpoints"][str(seed)][str(u)]','plan_spec["models"][name]'),
                ('schema="rf.world.input.v1"','schema="rf.quality.probe.v1",arm=arm,weights=fingerprint')]:
        check(code.count(a)==1,"collector changed")
        code=code.replace(a,b)
    scope=dict(vars(st),PHYSICS={k:st.PHYSICS[k] for k in ("L","H")},__file__=__file__,
               key=lambda *_:name,arm=arm,fingerprint=fingerprint,networks=lambda *_:nets)
    exec(compile(code,"<paired-physics-probe>","exec"),scope)
    with st.t.no_grad():scope["collect"](root,s,u,PANEL,trial)


def cases(spec):
    # Mark potential shared prefixes by actor; confirm all model and Adam tensors before sharing.
    groups={}
    for u in STEPS:
        for s in SEEDS:
            for arm in ARMS:
                mark=(u,s,spec["models"][tag(arm,s,u)]["actor"])
                groups.setdefault(mark,[]).append((arm,s,u))
    return list(groups.values())


def batch(root,workers):
    plan=manifest(root)
    for d in ("raw","receipts","logs","checks"):(root/d).mkdir(exist_ok=True)
    jobs=cases(plan)
    check(not (root/"probe.json").exists(),"already completed")
    started=time.time()
    def one(group):
        arm,s,u=group[0]
        name=tag(arm,s,u)
        record=root/"receipts"/(name+".json")
        if not record.exists():
            with (root/"logs"/("probe-"+name+".log")).open("xb") as f:
                subprocess.run([sys.executable,"-u","-B",__file__,str(root),"--case",arm,str(s),str(u),
                                "--aliases",*[v[0] for v in group[1:]]],stdout=f,stderr=subprocess.STDOUT,check=True)
        r=load(record)
        check(r["source"]==digest(__file__) and r["design"]==digest(root/"design.json") and
              r["file"]==digest(root/"raw"/(name+".npz")) and r["parent_repeats"]==320 and
              not r["warnings"] and not r["trial"],"probe receipt")
        if len(group)>1:
            a=load(root/"checks"/("alias-"+name+".json"))
            check(a["aliases"]==[v[0] for v in group[1:]] and a["fingerprint"]==r["weights"],"reuse")
        return digest(record)
    records={};failed=[];mapping={}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending={pool.submit(one,group):group for group in jobs}
        for ticket in as_completed(pending):
            group=pending[ticket]
            name=tag(*group[0])
            try:
                records[name]=ticket.result()
                for v in group:mapping[tag(*v)]=name
                print("ok",len(records),len(mapping),name,time.time(),flush=True)
            except Exception:
                failed.append(name)
                traceback.print_exc()
    save(root/"probe.json",dict(start=started,end=time.time(),workers=workers,source=digest(__file__),
         design=digest(root/"design.json"),records=records,failed=failed,mapping=mapping))
    check(not failed and len(mapping)==448,"incomplete")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--case",nargs=3)
    p.add_argument("--aliases",nargs="*",default=[])
    p.add_argument("--trial",action="store_true")
    p.add_argument("--workers",type=int,choices=range(1,21),default=12)
    a=p.parse_args()
    check(__debug__ and os.environ["CUDA_VISIBLE_DEVICES"]=="-1" and os.environ["CODEX_HOOK"]=="0","CPU")
    if a.case:
        arm,s,u=a.case;s=int(s);u=int(u)
        check(arm in ARMS and s in SEEDS and u in STEPS,"unplanned")
        if a.aliases:
            st.bind()
            fingerprint=networks(a.root,arm,s,u)[1]
            for b in a.aliases:
                check(networks(a.root,b,s,u)[1]==fingerprint,"shared actor, different optimizer or critic")
            save(a.root/"checks"/("alias-"+tag(arm,s,u)+".json"),dict(fingerprint=fingerprint,aliases=a.aliases))
        capture(a.root,arm,s,u,a.trial)
    else:batch(a.root,a.workers)
