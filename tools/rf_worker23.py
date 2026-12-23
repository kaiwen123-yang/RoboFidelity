"""Frozen-math 512-update workers and 8-policy external E12. No task dispatch here."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools.rf_pool import check,read,sha,write


def install(pool):
    """Share the physical graph and optimizer storage, preserve 8-wide operations."""
    from tools import rf_wide as wide
    import torch as t
    check(pool.s in (8,24),"tile shape")
    if pool.s==8:
        return
    tiles=[]
    for start in range(0,pool.s,8):
        sl=slice(start,start+8)
        b=object.__new__(wide.Bank)
        b.__dict__.update(vars(pool.bank))
        b.s=8
        b.p=[p[sl].detach().requires_grad_() for p in pool.bank.p]
        b.m,b.v=([p[sl] for p in seq] for seq in (pool.bank.m,pool.bank.v))
        b.step=pool.bank.step[sl]
        tiles.append((sl,b))

    def run(name,x,depth=None):
        return t.cat([b.run(name,x[sl],depth) for sl,b in tiles])

    def learn(batch):
        results=[]
        for sl,b in tiles:
            u=SimpleNamespace(s=8,w=pool.w,bank=b,gen=pool.gen[sl],sim=pool.sim,
                              device=pool.device,a=pool.a)
            results.append(wide.Pool.learn(u,[x[sl] for x in batch]))
        return tuple(t.cat(r) for r in zip(*results,strict=True))
    pool.bank.run=run
    pool.learn=learn


def train(folder,kind,dt,steps,seeds):
    check(len(set(seeds))==len(seeds) and steps in (2,12,512),"budget")
    if kind=="v3":
        from tools import rf_six_train as six
        check(dt==.2 and len(seeds) in (1,8,24),"V3 scope")
        folder.mkdir(parents=True)
        six.device_job(SimpleNamespace(out=folder,seeds=seeds,arm="high",updates=steps,cohort=0),
                       time.perf_counter())
        return
    from tools import rf_wide as wide
    check(kind in ("native","tile") and dt in (.2,1.,2.),"wide scope")
    args=SimpleNamespace(out=folder,arm=kind,device="cuda",seeds=seeds,slots=len(seeds),worlds=512,
            dt=dt,tolerance=1e-8,integrator="euler",determinism="constraint",iterations=0,soft_ms=0.,
            stack="4.2.0",allow_slow=False,nconmax=32,first_save=min(64,steps),save_every=64,
            snapshot_every=64,updates=steps,stop_after=0,threads=1,audit_state=True,resume=False,
            reverse_order=False)
    orig=wide.Pool.__init__
    def setup(p,*a,**kw):
        orig(p,*a,**kw)
        if kind=="tile":
            install(p)
    with patch.object(wide.Pool,"__init__",setup):
        wide.main(args)


def policies(run,pairs):
    import torch as t
    result=[]
    for seed,step in pairs:
        path=run/str(seed)
        folder=path.parent
        if not path.exists():
            # Multi-process layouts have distinct subfolders, no duplicate candidates.
            paths=list(run.glob("p*/"+str(seed)))
            check(len(paths)==1,"missing or duplicate seed")
            path=paths[0]
            folder=path.parent
        ck=path/f"update-{step:06d}.pt"
        source=read(path/"start.json")
        cp=t.load(ck,map_location="cpu",weights_only=True)
        proto=cp["protocol"]
        check(cp["seed"]==seed and cp["update"]==step and cp["treatment"]=="coupled"
              and cp["arm"]=="keep_avg" and proto["training_worlds"]==512
              and proto["decision_ms"]==20 and proto["feedback_ms"]==2,"identity")
        check(all(cp[k]==source[k] for k in ("initial_sha256","schedule_sha256")),"input identity")
        state=cp["optimizer"]["state"]
        check(len(state)==17 and all(int(x["step"])==32*step for x in state.values()),"Adam clock")
        row=json.loads((folder/"blocks.jsonl").read_bytes().splitlines()[step-1])
        if proto["project"]=="RoboFidelity-six-v1":
            check(proto==source["protocol"] and proto["method"]=="high","V3 protocol")
            recorded=row["checkpoint"][str(seed)]
        else:
            check(proto["project"]=="RoboFidelity-wide-v1" and source["arm"]==proto["method"]
                  and source["dt_ms"]==proto["dt_ms"],"wide protocol")
            recorded=next(x["checkpoint"]["sha256"] for x in row["lanes"] if x["seed"]==seed)
        check(sha(ck)==recorded,"checkpoint drift")
        h=hashlib.sha256()
        for name,v in sorted(cp["actor"].items()):
            check(bool(t.isfinite(v).all()),"nonfinite actor")
            h.update(name.encode());h.update(v.contiguous().numpy().tobytes())
        result.append((dict(seed=seed,method=proto["method"],update=step,actor=h.hexdigest(),
                            checkpoint=recorded),cp["actor"]))
    return result


def judge(run,out,step,seeds):
    from tools import rf_wide_eval as frozen
    check(len(seeds)==8 and len(set(seeds))==8,"fixed E12 batch")
    out.parent.mkdir(parents=True,exist_ok=True)
    with patch.object(frozen,"policies",policies):
        frozen.main(SimpleNamespace(run=run,out=out,pairs=[(s,step)for s in seeds],
                                    tmp="/dev/shm",cross_check=False))
    data=read(out)
    check(len(data["rows"])==8 and data["mjwarp"]=="4.0.0" and data["physics_ms"]==.2,"judge")
    check(data["raw"]==sha(out.with_name(out.stem+"-rows.json")),"score binding")


if __name__=="__main__":
    check(__debug__ and os.getenv("CODEX_HOOK")=="0" and not os.getenv("W61_SLOTS"),"isolation")
    mode,folder,*args=sys.argv[1:]
    if mode=="train":
        kind,dt,steps,*seeds=args
        train(Path(folder),kind,float(dt),int(steps),list(map(int,seeds)))
    elif mode=="judge":
        out,step,*seeds=args
        judge(Path(folder),Path(out),int(step),list(map(int,seeds)))
    else:
        raise ValueError(mode)
