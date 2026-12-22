"""Recheck the two orders of the frozen fifth screen without changing its queues."""
import json
import math
import os
from pathlib import Path
import sys
from statistics import mean
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools import rf_fuse_queue as queue
from tools.rf_world_state import check,digest,load,save
from robofidelity import fuse_plan as plan


def read(root,name,spec):
    done=root/"done"/(name+".json")
    rec=root/"records"/(name+".json")
    log=root/"logs"/(name+"-train.json")
    path=root/"run"/name
    out,r,clock=map(load,(done,rec,log))
    end=load(path/"complete.json")
    check(name==out["name"] and spec==out["spec"]==r["spec"]==load(root/"specs"/done.name)
          and spec["seeds"]==r["seeds"] and digest(rec)==out["record"],"identity "+name)
    check(clock["log"]==digest(log.with_suffix(".txt")) and clock["seconds"]==out["train_s"]
          and clock["started"]<clock["finished"] and math.isfinite(out["train_s"])
          and clock["seconds"]>=out["loop_s"]==r["loop_s"]>0,"timer "+name)
    check(digest(path/"complete.json")==r["proof"] and end["masks"]==r["masks"]==out["masks"]
          and all(digest(path/f)==end[k] for k,f in
                  (("run","run.json"),("blocks","blocks.jsonl"),("masks","masks.bin"))),"binding "+name)
    check(r["falls"]==out["falls"] and r["warnings"]==out["warnings"] and
          r["steps_all"]==out["steps"],"counters "+name)
    check(len(spec["seeds"])==8 and spec["updates"]==24,"scope")
    check(out["initial"]=={s:v["init"] for s,v in r["learners"].items()},"initial states")
    ck=0
    for seed in map(str,spec["seeds"]):
        d=path/seed
        p=d/"progress.jsonl"
        check(digest(p)==end["logs"][seed] and len(p.read_bytes().splitlines())==24
              and end["actors"][seed]==load(d/"result.json")["actor_hash"],"learner log")
        snapshots=r["learners"][seed]["checkpoints"]
        check(set(snapshots)=={"1","24"},"checkpoint clocks")
        for step,row in snapshots.items():
            f=d/f"update-{int(step):06d}.pt"
            if f.is_file():
                check(digest(f)==row["checkpoint"],"state digest")
                ck+=1
            else:
                db=load(root/"upload/verified.json")
                check(db["waves"][name]["record"]==digest(rec) and db["assets"][name+".zip"]["downloaded"]
                      and db["cleaned"][str(f.relative_to(root))]["sha256"]==row["checkpoint"],"release coverage")
    return dict(train_s=clock["seconds"],loop_s=r["loop_s"],steps=out["steps"],falls=out["falls"],
                warnings=out["warnings"],before=clock["other_before"],after=clock["other_after"],
                start=clock["started"],end=clock["finished"],shared=out["shared"],local_states=ck,
                record=digest(rec),receipt=digest(done),masks=r["masks"],timer=digest(log)),out["initial"]


def stage(root,cfg,i):
    tag=f"s{i}-"
    file=root/"results"/(tag+"audit.json")
    saved=load(file)
    rows={}
    starts=None
    for name in cfg["sequence"]:
        if not name.startswith(tag):continue
        k=name[len(tag):]
        row,initial=read(root,name,cfg["screen"][name])
        check(row["train_s"]==saved["times"][k],"duration")
        if starts is None:starts=initial
        check(initial==starts,"cohort")
        rows[k]=row
    check(list(rows)==list(plan.SCREEN if i==1 else reversed(plan.SCREEN)),"execution order")
    for a,b in zip(list(rows.values()),list(rows.values())[1:]):check(a["end"]<=b["start"],"overlap")
    tests={}
    for k in rows:
        ref=None
        if k!="shared" and cfg["screen"][tag+k]["arm"]=="L_ratio":ref="shared"
        elif k.startswith("fast"):ref=k[4:]
        if ref is None:continue
        proof=saved["comparisons"][k]
        check(proof["reference"]==tag+ref,"control mismatch")
        redo=min(rows[k]["local_states"],rows[ref]["local_states"])==16
        if redo:
            rerun=queue.prove(root,tag+ref,tag+k)
            check(json.loads(json.dumps(rerun))==proof,"proof drift "+k)
        if proof["exact"]:check(rows[k]["masks"]==rows[ref]["masks"],"changed membership")
        tests[k]=dict(reference=ref,exact=proof["exact"],recomputed=redo,first=proof.get("first"))
    check(len(tests)==12 and tests.keys()==saved["comparisons"].keys(),"comparison set")
    return dict(audit=digest(file),runs=rows,proofs=tests,total_s=sum(x["train_s"] for x in rows.values()))


def reduce_stages(stages):
    scores={i:{k:r["train_s"] for k,r in b["runs"].items()} for i,b in stages.items()}
    exact={i:{k:r["exact"] for k,r in b["proofs"].items()} for i,b in stages.items()}
    pick=plan.select(scores,exact)
    def contrast(k,base):
        pairs=[1-t[k]/t[base] for t in scores.values()]
        return dict(saved_pct=[100*x for x in pairs],mean_saved_pct=100*mean(pairs),
                    pooled_saved_pct=100*(1-sum(t[k] for t in scores.values())/sum(t[base] for t in scores.values())))
    refs=["two","shared",pick["reference"]]+[("fast" if k in pick["fast_fixed"] else "")+k for k in ("period","low")]
    contrasts={k:{b:contrast(k,b) for b in refs} for k in plan.CHOICES}
    for k,b in (("dualjt","dual"),("dualmv","dual"),("both","dual"),("both","sharedjt"),("sharedjt","shared")):
        contrasts[k][b]=contrast(k,b)
    jobs=plan.expand(pick)
    return dict(**pick,jobs=jobs,order=list(jobs)),contrasts


def run(root,out):
    cfg=load(root/"plan.json")
    check(cfg==queue.design(root) and len(cfg["sequence"])==38,"pinned inputs")
    stages={i:stage(root,cfg,i) for i in (1,2)}
    decision,contrasts=reduce_stages(stages)
    file=root/"results/selection.json"
    check(decision==load(file),"decision mismatch")
    save(out,dict(source=digest(__file__),plan=digest(root/"plan.json"),selection=digest(file),blocks=stages,
         winner=decision["winner"],fixed=decision["fast_fixed"],long=decision["order"],
         eligibility=decision["candidates"],contrasts=contrasts,
         scope="Training process includes startup and writeout, 24 updates, no independent E12. Shared GPU."))


if __name__=="__main__":
    check(__debug__ and os.getenv("CUDA_VISIBLE_DEVICES")=="-1","CPU")
    run(Path(sys.argv[1]),Path(sys.argv[2]))
