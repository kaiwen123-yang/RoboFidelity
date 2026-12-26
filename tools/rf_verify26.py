"""Development controls: exact E12 grouping, solver console cost, disturbance and pickup ablations."""
from __future__ import annotations

from pathlib import Path
import json
import os
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools.rf_pool import read,sha,write,check
from tools.rf_reconcile26 import GPU,CPU,signature,score


def jobs(root):
    d={}
    for robot in ("g1","panda"):
        for seed in range(2317101,2317113):
            for ms in (1,2):
                k=f"{robot}-{ms}-{seed}"
                d[k]=dict(kind="control",cpu=True,robot=robot,seed=seed,ms=ms,
                          source=sha(root.parent/"long23cpu/results"/(k+".json")))
    for b in (1,2):
        for width in ((8,16,24) if b==1 else (24,16,8)):
            k=f"e{b}-w{width}"
            parent=f"b{b}-tile02"
            d[k]=dict(kind="judge",python="py40",block=b,width=width,parent=parent,
                      source=sha(root.parent/"long23/receipts"/(parent+".json")),step=512)
        for cap in ((4,6,8,10,30) if b==1 else (30,10,8,6,4)):
            d[f"print{b}-c{cap}"]=dict(kind="console",block=b,cap=cap,updates=8)
    return d


def batches(seeds, width):
    check(len(set(seeds))==len(seeds)==24 and width in (8,16,24),"same 24 learners")
    return [seeds[i:i+width] for i in range(0,len(seeds),width)]


def judge(root, folder, job):
    ref=root.parent/"long23"
    name=job["parent"]
    tr=ref/"receipts"/(name+".json")
    check(sha(tr)==job["source"] and read(tr)["plan"]==GPU,"training receipt")
    seeds=read(tr)["job"]["seeds"]
    u=job["step"]
    expected={}
    for i in range(3):
        k=f"{name}-e{u}-{i}"
        r=read(ref/"receipts"/(k+".json"))
        path=ref/"eval"/(k+"-rows.json")
        check(r["verified"] and r["plan"]==GPU and sha(path)==r["raw"],"raw E12")
        for x in read(path)["rows"]:
            expected[x["seed"],x["panel"]]=signature(x)
    check(len(expected)==72,"previous coverage")
    then=time.perf_counter()
    costs=[]
    actual={}
    for i,seq in enumerate(batches(seeds,job["width"])):
        out=folder/f"batch-{i}.json"
        cmd=[sys.executable,"-B","-u",__file__,"score",str(ref/"train"/name),str(out),str(u),*map(str,seq)]
        tick=time.perf_counter()
        subprocess.run(cmd,check=True)
        elapsed=time.perf_counter()-tick
        summary=read(out)
        raw=out.with_name(out.stem+"-rows.json")
        check(sha(raw)==summary["raw"] and summary["physics_ms"]==.2 and summary["mjwarp"]=="4.0.0","judge")
        data=read(raw)
        check(data["worlds"]==1152*len(seq) and data["physics_steps"]==data["worlds"]*60000,"work")
        for row in data["rows"]:
            key=row["seed"],row["panel"]
            check(key not in actual and key[0] in seq and row["update"]==u,"panel identity")
            actual[key]=signature(row)
        check({r["seed"] for r in summary["rows"]}==set(seq),"policy list")
        for r in summary["rows"]:
            score(r)
        costs.append(dict(cold_s=elapsed,loop_s=data["loop_s"],inside_s=data["elapsed_s"],
                          policies=len(seq),raw=summary["raw"],sha256=sha(out)))
    total=time.perf_counter()-then
    check(actual.keys()==expected.keys(),"missing E12")
    changed=[k for k in expected if actual[k]!=expected[k]]
    return dict(eligible=not changed,first=changed[:1],matched=72-len(changed),costs=costs,wall_s=total,
                decisions=24*1152*600,scope="Same archived actors and all raw rows, not a training speedup.")


def score_child(run,out,u,*seeds):
    from tools import rf_wide_eval as locked, rf_worker23 as w
    with patch.object(locked,"policies",w.policies):
        locked.main(SimpleNamespace(run=Path(run),out=Path(out),pairs=[(int(s),int(u)) for s in seeds],
                                    tmp="/dev/shm",cross_check=False))


def print_child(out,block,cap,quiet,updates):
    import mujoco_warp as mw
    from tools import rf_wide as wide
    block,cap,updates=map(int,(block,cap,updates))
    first=970001+8*(block-1)
    args=SimpleNamespace(out=Path(out),arm=f"c{cap}",device="cuda",seeds=list(range(first,first+8)),
        slots=8,worlds=512,dt=2.,tolerance=1e-8,integrator="euler",determinism="constraint",
        iterations=cap,soft_ms=0.,stack="4.2.0",allow_slow=False,nconmax=32,first_save=updates,
        save_every=updates,snapshot_every=64,updates=updates,stop_after=0,threads=1,audit_state=True,
        resume=False,reverse_order=False)
    original=mw.put_model
    def change(*a,**kw):
        m=original(*a,**kw)
        mask=int(mw.OverflowType.ITERATIONS)
        before=int(m.opt.warn_overflow)
        check(bool(before&mask),"iterations were not printed")
        if quiet=="quiet":
            m.opt.warn_overflow &= ~mw.OverflowType.ITERATIONS
        check(before^int(m.opt.warn_overflow)==(mask if quiet=="quiet" else 0),"unintended change")
        return m
    with patch.object(mw,"put_model",change):
        wide.main(args)


def console(folder,job):
    # The same sink in both arms. The native overflow bit and the counters stay enabled.
    data={}
    order=["printed","quiet"] if job["block"]==1 else ["quiet","printed"]
    snapshots={}
    for mode in order:
        out=folder/mode
        cmd=[sys.executable,"-B","-u",__file__,"print",str(out),str(job["block"]),
             str(job["cap"]),mode,str(job["updates"])]
        log=folder/(mode+".log.zst")
        start=time.perf_counter()
        with subprocess.Popen(["zstd","-q","-1","-o",str(log),"-"],stdin=subprocess.PIPE) as z:
            child=subprocess.run(cmd,stdout=z.stdin,check=False)
            z.stdin.close()
            check(z.wait()==0 and child.returncode==0,"solver trial or compression")
        cold=time.perf_counter()-start
        done=read(out/"complete.json")
        check(sha(out/"blocks.jsonl")==done["blocks"] and done["updates"]==job["updates"],"training")
        rows=[json.loads(row) for row in (out/"blocks.jsonl").read_bytes().splitlines()]
        check(len(rows)==job["updates"] and all(len(r["lanes"])==8 for r in rows),"console coverage")
        marks=[]
        for row in rows:
            stamps=[]
            for lane in row["lanes"]:
                if "checkpoint" in lane:
                    lane["checkpoint"]=lane["checkpoint"]["identity"]
                stamps.append(signature(lane))
            marks.append(stamps)
        snapshots[mode]=marks
        data[mode]=dict(cold_s=cold,loop_s=done["loop_s"],timing=done["spent"],blocks=done["blocks"],
            warnings=sum(z["totals"]["warned"] for z in done["learners"].values()),
            log_bytes=log.stat().st_size,log_sha=sha(log),trace=marks)
    first=next(([u+1,i] for u,(a,b) in enumerate(zip(*snapshots.values(),strict=True))
                for i,(x,y) in enumerate(zip(a,b,strict=True)) if x!=y),None)
    return dict(eligible=first is None,first=first,modes=data,order=order,
                scope="8 updates and one compressed sink, no long-run timing correction.")


def calibration():
    """Retrieve the exact Task subclass used in long23cpu without starting training."""
    from tools import rf_cross_train as base, rf_cross_challenge as old
    from robofidelity import cross22 as lib
    classes=[]
    with patch.object(base,"train",lambda *args:classes.append(lib.Task)):
        old.train(None,None)
    return classes[0]


def control(root,job):
    from robofidelity import cross22 as lib
    t=lib.t
    t.set_num_threads(1)
    robot,ms,seed=(job[k] for k in ("robot","ms","seed"))
    k=f"{robot}-{ms}-{seed}"
    old=root.parent/"long23cpu"
    src=old/"results"/(k+".json")
    row=read(src)
    check(sha(src)==job["source"] and row["plan"]==CPU and row["finished"],"original run")
    ck=old/"run"/k/"u512.pt"
    check(sha(ck)==row["checkpoints"]["512"]["sha256"],"source weights")
    net=t.load(ck,map_location="cpu",weights_only=True)
    check(net["update"]==512 and net["seed"]==seed and net["robot"]==robot,"trained actor")
    actor,_=lib.network(row["observation"],row["model"][2],"cpu",seed)
    actor.load_state_dict(net["actor"])
    actor.eval()
    original=calibration()
    with patch.object(lib,"Task",original):
        anchor=lib.evaluate(robot,actor,2391201,48)
    check(anchor==row["scores"]["512"],"changed native replay")
    results={}
    modes=["full","no_push","hidden_push","half_push"] if robot=="g1" else ["full","narrow","wider","no_lift"]
    for mode in modes:
        class Intervention(original):
            def starts(self,mask):
                q,v=super().starts(mask)
                if robot=="panda":
                    q[:,9:11]=self.home[9:11]+(q[:,9:11]-self.home[9:11])*dict(narrow=.5,wider=1.5).get(mode,1.)
                return q,v
            def observe(self):
                obs=super().observe()
                if mode=="hidden_push":
                    obs[self.age<22,-2:]=0.
                return obs
            def control(self,a):
                ctrl,force=super().control(a)
                if mode=="no_lift":
                    ctrl=self.u0+a*self.scale
                    ctrl[:,7]=.003+.010*a[:,7]
                    ctrl=ctrl.clamp(self.lo,self.hi)
                return ctrl,force*dict(no_push=0.,half_push=.5).get(mode,1.)
        with patch.object(lib,"Task",Intervention):
            for panel in (2614201,2614202):
                for label,policy in (("zero",None),("trained",actor)):
                    out=lib.evaluate(robot,policy,panel,48)
                    results[f"{mode}-{panel}-{label}"]=out
    return dict(eligible=True,source=sha(ck),anchor_sha=signature(anchor),results=results,
        scope="Native 1 ms, frozen actors. Hidden push removes advance information until push onset. No push retains cue. No GPU credit.")


def measure(root,folder,job):
    if job["kind"]=="control":
        return control(root,job)
    if job["kind"]=="judge":
        return judge(root,folder,job)
    check(job["kind"]=="console","kind")
    return console(folder,job)


if __name__=="__main__":
    check(__debug__ and os.getenv("CODEX_HOOK")=="0","environment")
    {"score":score_child,"print":print_child}[sys.argv[1]](*sys.argv[2:])
