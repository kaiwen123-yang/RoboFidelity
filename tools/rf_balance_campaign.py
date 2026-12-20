"""Finite work queue for fresh full-scale Go2 balance trials. No calendar cutoffs."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
import time
import subprocess
from unittest.mock import patch
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools import rf_behavior_campaign as c, rf_behavior_audit as audit, rf_behavior_review as review
from tools import rf_behavior_receipt as receipt, rf_balance_fit as fit
from tools.rf_world_state import check,digest,save,load
from robofidelity import balance20 as b,behavior

PINS=tuple(sorted(set(c.SCRIPTS)|{
    "tools/rf_balance_train.py","tools/rf_balance_fit.py","tools/rf_balance_campaign.py",
    "tools/rf_behavior_receipt.py","tools/rf_behavior_review.py","tools/rf_go2_persistence.py",
    "tools/rf_world_state.py","tools/rf_six_campaign.py","tools/rf_six_export.py",
    "tools/rf_balance_probe.py","tools/rf_balance_report.py","tools/rf_behavior_shadow.py",
    "tools/rf_behavior_probe_report.py","tools/rf_behavior_fit.py","tools/rf_behavior_source.py",
    "tools/rf_behavior_snapshot.py","robofidelity/balance20.py","robofidelity/six.py"}))
NAMES=(*b.EXTRA,"ordinary_coverage32","next_quarters")
PILOTS=["N_q50","N_adapt","L_q50","N_event","N_q50-solo"]


def put(p,d):
    if not p.exists():save(p,d)
    check(load(p)==json.loads(json.dumps(d,allow_nan=False)),p.name+" changed")


def verify_roles(folder):
    meta=load(folder/"run.json")
    arm=meta["method"]
    rows=audit.verify_mask(folder,meta)
    data=np.array([r["balance"] for r in rows])
    check(data.shape==(meta["updates"],len(meta["seeds"]),len(NAMES)) and np.isfinite(data).all(),"balance shape")
    if arm!="high":
        check(np.allclose(data[:,:,1:4].sum(2),128,rtol=0,atol=1.e-6),"role budget")
        if arm not in b.LEGACY and arm not in ("N_cap","N_none"):
            check(np.allclose((data[:,:,0]-data[:,:,7])*512,data[:,:,1]),"event discrepancy")
        if arm.split("_")[1] in ("q25","q50","q75","full","tail","phys"):
            want=(128-data[:,:,1])*b.RATIOS[arm.split("_")[1]]/4
            check(((want>=data[:,:,2])&(want-data[:,:,2]<1)).all(),"risk seats")
    check((data[:,:,15]>=0).all() and (data[:,:,15]<=1).all(),"coverage")
    return dict(fields=NAMES,per_seed=data.mean(0).tolist(),early=data[:min(64,len(data))].mean(0).tolist(),
                late=data[-64:].mean(0).tolist(),updates=len(rows),mask=digest(folder/"masks.bin"))


def prepare(root):
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="-1","CPU preflight")
    old=root.parent/"behave18"
    q=root/"checks"
    frozen=load(root/"models/decision.json")
    check(frozen["code"]==digest(b.__file__) and frozen["source"]==digest(fit.__file__),"predictor")
    check(digest(old/"models/local.json")==digest(root/"models/local.json"),"control heads")
    check(all(digest(old/"bundles"/f"{k[:k.rfind('-')]}-probe{k.split('-')[-1]}.zip")==v
              for k,v in frozen["panels"].items()),"model inputs")
    pilot={}
    for name in PILOTS:
        folder=q/name
        end=load(folder/"complete.json")
        run=load(folder/"run.json")
        check(end["run"]==digest(folder/"run.json") and end["blocks"]==digest(folder/"blocks.jsonl") and
              end["masks"]==digest(folder/"masks.bin") and run["updates"]==4 and
              run["source"]["backend"]["balance"]==digest(ROOT/"tools/rf_balance_train.py") and
              run["source"]["backend"]["selector"]==digest(b.__file__),"pilot")
        pilot[name]=verify_roles(folder)
    proof=audit.compare(q/"N_q50",q/"N_q50-solo",4,[957001])
    pack=np.fromfile(q/"N_q50/masks.bin",dtype=np.uint8).reshape(4,32,8,64)
    solo=np.fromfile(q/"N_q50-solo/masks.bin",dtype=np.uint8).reshape(4,32,1,64)
    check(np.array_equal(pack[:,:,0],solo[:,:,0]),"solo mask")
    check(len(set(pilot[k]["mask"] for k in PILOTS[:4]))>=3,"collapsed selectors")
    check(all(audit.ident(q/name/str(s))==audit.ident(q/"N_q50"/str(s))
              for name in PILOTS[:4] for s in range(957001,957009)),"pilot starts")
    put(root/"preflight.json",dict(pilot=pilot,solo=proof,solo_masks=True))
    waves=b.schedule()
    fresh={s for v in waves.values() for s in v["seeds"]}
    prior={s for v in load(old/"design.json")["waves"].values() for s in v["seeds"]}
    check(len(waves)==48 and len(fresh)==32 and not fresh&prior and not fresh&set(frozen["trained"]),"seed overlap")
    plan=dict(schema="rf.balance20.v1",worlds=4096,updates=512,rollout=32,policy_worlds=512,
        programs={k:digest(ROOT/k) for k in PINS},preflight=digest(root/"preflight.json"),
        local=digest(root/"models/local.json"),forecast=digest(root/"models/decision.json"),
        fields=NAMES,waves=waves,order=list(waves),budget=128,blocks=4,landmarks=b.STEPS,
        exploration_arms=b.GRID,primary_arms=b.PRIMARY,primary="N_q50 vs N_event paired E12 success at 512",
        secondary="falls, consecutive qualification, three panels, failure classes, raw gates, exposure",
        forecast_primary="384 body_physics vs body_history on held-out seeds, success and fall MAE",
        accounting="D54 shared GPU, wall time descriptive only; no exclusive speed claim")
    put(root/"design.json",plan)
    print("ready",digest(root/"design.json"),len(waves),len(fresh),flush=True)


def issue(root,folder,u):
    dest=folder/f"forecast-{u}.json"
    if dest.exists():return
    meta=load(folder/"run.json")
    model=load(root/"models/decision.json")
    x=fit.history(folder,u,meta["seeds"])
    pred={name:fit.forecast(x,m) for name,m in model["forecast"][str(u)].items()}
    result={}
    for i,s in enumerate(meta["seeds"]):
        file=folder/str(s)/f"update-{u:06d}.pt"
        h=digest(file)
        with (folder/str(s)/"progress.jsonl").open("rb") as f:
            for _ in range(u):entry=json.loads(next(f))
        check(h==entry["checkpoint"]["sha256"] and entry["update"]==u,"checkpoint")
        result[s]=dict(inputs=x[i].tolist(),checkpoint=h,estimates={k:v[i].tolist() for k,v in pred.items()})
    now=load(folder/"live.json")["update"]
    check(u<=now<512,"forecast must be prospective")
    save(dest,dict(run=digest(folder/"run.json"),model=digest(root/"models/decision.json"),
        rows=result,step=u,at_update=now,created=time.time(),source=digest(__file__)))
    print(c.clock(),"issued",folder.name,u,now,digest(dest),flush=True)


def train(root,w,plan):
    spec=plan["waves"][w]
    folder=root/"run"/w
    timing=root/"log"/(w+".time")
    file=root/"records"/(w+".json")
    if not timing.exists():
        check(not folder.exists(),"existing partial wave: "+w)
        cmd=[sys.executable,"-B","-u",str(ROOT/"tools/rf_balance_train.py"),str(root),w]
        print(c.clock(),"start",w,spec["seeds"],flush=True)
        start=time.time();t0=time.monotonic()
        with (root/"log"/(w+".log")).open("xb") as log:
            proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
            pending=set(b.STEPS)
            while proc.poll() is None:
                if (folder/"live.json").exists() and pending:
                    u=load(folder/"live.json")["update"]
                    for step in sorted(pending):
                        if step<=u:
                            try:issue(root,folder,step)
                            except (OSError,ValueError,StopIteration) as exc:
                                print(c.clock(),"forecast retry",w,step,str(exc)[:180],flush=True)
                            else:pending.remove(step)
                try:proc.wait(timeout=3)
                except subprocess.TimeoutExpired:pass
        save(timing,dict(wave=w,rc=proc.returncode,started=start,ended=time.time(),wall_s=time.monotonic()-t0,
                         issued=sorted(set(b.STEPS)-pending),source=digest(__file__)))
    clock=load(timing)
    check(clock["rc"]==0 and clock["issued"]==list(b.STEPS),"incomplete training/forecast")
    if not file.exists():
        roles=verify_roles(folder)
        rec=audit.audit(root,folder,spec["cohort"],spec["arm"],spec["seeds"])
        check(clock["wall_s"]>=rec["internal_s"] and rec["source"]["backend"]["balance"]==
              plan["programs"]["tools/rf_balance_train.py"],"training identity")
        dest=root/"bundles"/(w+".tar.zst")
        if not dest.exists():arc=audit.archive(folder,dest)
        else:
            check(len(subprocess.check_output(["tar","--zstd","-tf",str(dest)]).splitlines())==104,"partial archive")
            arc=dict(name=dest.name,bytes=dest.stat().st_size,sha256=digest(dest),files=104)
        rec.update(clock=clock,roles=roles,archive=arc)
        save(file,rec)
    row=load(file)
    check(row["design"]==digest(root/"design.json") and row["evidence"]==digest(folder/"complete.json")
          and row["archive"]["sha256"]==digest(root/"bundles"/(w+".tar.zst")),"binding")
    print(c.clock(),"training verified",w,round(row["clock"]["wall_s"],2),flush=True)
    return row


def verify_coverage(root,rec,w):
    # Keep each independently missed gate, not just the first unmet condition.
    result={}
    for step in audit.POINTS:
        report=load(root/"scores"/f"{w}-{step}.json")
        by_seed={}
        for x in report["rows"]:
            all_bits=(1<<320)-1
            full=int.from_bytes(bytes.fromhex(x["mask"]["full"]),"little")
            values=by_seed.setdefault(x["seed"],dict(complete=0,no_exchange_complete=0,
                other_gates_pass=0,strict=0,by_panel={}))
            raw=sum((v>0)<<j for j,v in enumerate(x["exchange"]))
            other=all_bits
            for name in ("full","before","dense_settled","speed","progress","position_ok"):
                other&=int.from_bytes(bytes.fromhex(x["mask"][name]),"little")
            check((other&raw).bit_count()==x["strict"],"strict gate")
            values["complete"]+=full.bit_count()
            values["no_exchange_complete"]+=(full&~raw).bit_count()
            values["other_gates_pass"]+=other.bit_count()
            values["strict"]+=x["strict"]
            values["by_panel"][x["panel"]]=dict(counts=x["counts"],all384=x["all384"])
        result[step]=by_seed
    return result


def run(root):
    plan=load(root/"design.json")
    check(plan["order"]==list(b.schedule()) and plan["waves"]==b.schedule(),"schedule changed")
    c.pins(root,plan)
    proof={}
    with patch.object(c,"train",train),patch.object(c,"evaluate",receipt.evaluate),\
            patch.object(c,"ENDPOINTS",behavior.ENDPOINTS,create=True):
        for w in plan["order"]:
            c.pins(root,plan)
            path=root/"analysis"/(w+".json")
            if not path.exists():c.run_wave(root,w,plan)
            a=load(path);r=load(root/"records"/path.name)
            check(a["train"]==digest(root/"records"/path.name) and a["arm"]==r["method"] and
                  r["seeds"]==plan["waves"][w]["seeds"],"wave binding")
            out=root/"checks"/path.name
            if not out.exists():
                summary=review.review(root,w)
                save(out,dict(wave=w,train=a["train"],score=digest(path),review=digest(root/"review"/path.name),
                              confirmed=summary["confirmed"],gates=verify_coverage(root,r,w)))
            proof[w]=digest(out)
            print(c.clock(),"accepted",w,len(proof),a["pass_rate"],a["fall_rate"],flush=True)
    put(root/"finished.json",dict(design=digest(root/"design.json"),waves=proof))
    print(c.clock(),"finished",len(proof),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("mode",choices=["prepare","run"])
    args=cli.parse_args()
    check(__debug__ and os.getenv("CODEX_HOOK")=="0" and not os.getenv("W61_SLOTS"),"queue scope")
    with (args.root/"owner.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        (prepare if args.mode=="prepare" else run)(args.root.resolve())
