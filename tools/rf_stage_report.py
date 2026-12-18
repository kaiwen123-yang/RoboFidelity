"""Offline comparison of all eight new and six previously measured Go2 methods."""
from __future__ import annotations
import argparse
import itertools
from pathlib import Path
import statistics as st
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools")]
from robofidelity.six import digest
from robofidelity.stages import ORDER,REUSE,PROFILE,SEEDS,scheduled,expected_steps
from tools import rf_six_report as old
from tools.rf_six_campaign import check,load
from tools.rf_six_evaluate import PANELS,STEPS
from tools.rf_stage_eval import reusable

DESIGN=ROOT/"data/stages/design.json"
SAME_COST=(("late256","early256"),("late128","early128"),("ramp","reverse"),
           ("ramp","uniform20"),("adaptive","ramp"),("adaptive","reverse"),("adaptive","uniform20"),
           *(("late128",a) for a in ("periodic","event","random","learning")))
SWITCH=(("late128","low",384),("late256","low",256),("early128","high",128),("early256","high",256))


def historical(arm):
    plan=load(DESIGN)["reuse"][arm]
    check(digest(old.BASE/"training"/f"{arm}-512.json")==plan["record"],"historical training")
    for u,h in plan["evals"].items():
        check(digest(old.BASE/"evaluation"/f"{arm}-{u}.json")==h,"historical score")
    return old.train(old.BASE,arm)


def training(path,arm):
    r=load(path)
    plan=load(DESIGN)
    check(arm in ORDER and r["method"]==arm and r["update"]==512 and not r["trial"] and
          r["worlds"]==4096 and r["total_decisions"]==67108864 and
          r["design"]==digest(DESIGN),"training identity")
    check(r["source"]["source"]==plan["programs"]["tools/rf_stage_train.py"] and
          r["source"]["rule"]==plan["programs"]["robofidelity/stages.py"],"wrong trainer")
    check(r["elapsed_s"]==r["process"]["process_s"]>=r["full_s"]>=r["loop_s"]>0 and
          r["process"]["returncode"]==0 and r["process"]["method"]==arm,"process clock")
    check(r["physics_per_lane"]==expected_steps(arm) and r["fine"]==scheduled(arm)
          and r["by_phase"]==[128*n for n in PROFILE[arm]] and len(r["quota"])==512,"budget")
    for i in range(0,512,8):
        block=r["quota"][i:i+8]
        n=PROFILE[arm][i//128]
        d=4 if arm=="adaptive" and i<384 else 0
        check(sum(block)==8*n and max(abs(k-n) for k in block)<=d,"eight-update quota")
    a=r["archive"]
    check(a["files"]==100 and a["name"]==arm+".tar.zst" and 0<a["bytes"]<256*1024**2 and
          len(bytes.fromhex(a["sha256"]))==32,"archive manifest")
    ids=load(old.BASE/"preflight.json")["initial"]
    check(set(r["learners"])==set(ids),"training seeds")
    for seed,v in r["learners"].items():
        check(v["init"]==ids[seed] and set(map(int,v["checkpoints"]))=={1,*STEPS},"paired initial states")
        check([b["end"] for b in v["windows"]]==list(STEPS),"training windows")
        for k in ("falls","joint_limit_events","warn_any","partial","exchange_events"):
            check(sum(b[k] for b in v["windows"])==v["counts"][k],"training event count")
    return r


def fresh(data,clock,r,u):
    arm=r["method"]
    check(clock["returncode"]==0 and clock["source"]==digest(ROOT/"tools/rf_stage_eval.py") and
          clock["wall_s"]>=data["elapsed_s"]>=data["loop_s"]>0,"timing")
    check(data["method"]==arm and data["update"]==u and data["matrix"]==PANELS and
          data["script"]==digest(ROOT/"tools/rf_six_evaluate.py") and
          data["runner"]==digest(ROOT/"tools/rf_long_eval.py") and
          data["solver"]=="fixed" and data["training_updates"]==0 and
          data["gpu"]==r["device"] and all(data[k]==r[k] for k in ("torch","warp","mjwarp")) and
          data["configuration"]==load(old.BASE/"evaluation/high-512.json")["configuration"],"evaluation identity")
    check(data["worlds"]==9216 and data["physics_steps"]==552960000 and
          data["locked_crosscheck"]==([0,9,18] if u==512 else []) and
          data["calls"] and all(x>0 for x in data["calls"].values()),"coverage")
    rows={}
    for (panel,s),row in zip(itertools.product(PANELS,SEEDS),data["rows"],strict=True):
        check((row["method"],row["update"],row["seed"],row["panel"])==(arm,u,s,panel),"lane")
        ck=r["learners"][str(s)]["checkpoints"][str(u)]
        check(all(row[k]==v for k,v in ck.items()),"policy")
        old.qualify_row(row)
        rows[panel,s]=row
    out={}
    for s in SEEDS:
        batch=[rows[p,s] for p in PANELS]
        points=[x["strict"] for x in batch]
        safety={k:sum(x["all384"][k] for x in batch) for k in ("fall","joint_limit","nonfinite","warnings")}
        out[s]=dict(**dict(zip(PANELS,points)),**safety,passed=sum(points),
                    settled=sum(x["counts"]["dense_settled"] for x in batch),
                    attained=old.passing(points,safety["fall"]) and not(safety["nonfinite"] or safety["joint_limit"]))
    return out,clock["wall_s"]


def score(base,r,u,receipt,prior):
    arm=r["method"]
    p=base/"scores"/f"{arm}-{u}.json"
    alias=p.with_suffix(".ref.json")
    if receipt["reused"]:
        check(not p.exists() and not p.with_suffix(".time").exists() and
              digest(alias)==receipt["sha256"],"reference conflict")
        ref=load(alias)
        parent=ref["parent"]
        saved=prior[parent]
        check(reusable(arm,u,r,saved) and ref["method"]==arm and ref["update"]==u and
              ref["checkpoints"]=={s:x["checkpoints"][str(u)] for s,x in r["learners"].items()} and
              ref["sha256"]==load(DESIGN)["reuse"][parent]["evals"][str(u)] and
              ref["adapter"]==digest(ROOT/"tools/rf_stage_eval.py") and ref["new_simulation_s"]==0,
              "reference identity")
        rows,secs=old.evaluate(old.BASE,saved,u)
        check(secs==ref["equivalent_s"],"old clock")
    else:
        timefile=p.with_suffix(".time")
        t=load(timefile)
        check(not alias.exists() and digest(p)==t["sha256"]==receipt["sha256"] and
              digest(timefile)==receipt["timer"],"fresh bindings")
        rows,secs=fresh(load(p),t,r,u)
    check(secs==receipt["equivalent_s"],"score clock")
    return rows,secs


def group(r,steps,costs,actual):
    total=0.
    timing={}
    for u in STEPS:
        total+=costs[u]
        elapsed=r["elapsed_s"] if u==512 else r["timing"][str(u)]["from_process_s"]
        timing[u]=dict(train_s=elapsed,eval_s=costs[u],train_and_eval_s=elapsed+total)
    last=steps[512]
    hits={s:old.first_pair({u:steps[u][s]["attained"] for u in STEPS}) for s in SEEDS}
    return dict(train_s=r["elapsed_s"],eval_s=total,new_eval_s=actual,
        train_and_eval_s=total+r["elapsed_s"],timing=timing,physics_per_lane=r["physics_per_lane"],
        success_pct=100*sum(v["passed"] for v in last.values())/7680,
        fall_pct=100*sum(v["fall"] for v in last.values())/9216,
        panel_pct={k:100*sum(v[k] for v in last.values())/2560 for k in PANELS},
        final_qualified=sum(v["attained"] for v in last.values()),confirmed=sum(bool(v) for v in hits.values()),
        hits=hits,first_and_confirmation_s={s:[timing[u]["train_and_eval_s"] for u in hit] if hit else None
                                           for s,hit in hits.items()})


def contrasts(groups,rows):
    out={}
    pairs=[*SAME_COST,*[(a,b) for a,b,_ in SWITCH],*((a,"high") for a in ORDER)]
    for a,b in dict.fromkeys(pairs):
        x,y=groups[a],groups[b]
        if (a,b) in SAME_COST:
            check(x["physics_per_lane"]==y["physics_per_lane"],"unequal comparison")
        d=old.compare(rows[a][512],rows[b][512])
        for name in ("train_s","train_and_eval_s"):
            d[name+"_saving_pct"]=100*(1-x[name]/y[name])
        d["by_update_pp"]={u:100*st.mean(rows[a][u][s]["passed"]-rows[b][u][s]["passed"]
                                        for s in SEEDS)/960 for u in STEPS}
        d["per_panel_delta_pp"]={p:x["panel_pct"][p]-y["panel_pct"][p] for p in PANELS}
        d["same_physics"]=x["physics_per_lane"]==y["physics_per_lane"]
        out[a+"-minus-"+b]=d
    for a,b,cut in SWITCH:
        d=out[a+"-minus-"+b]
        d["change_since_switch_pp"]=d["by_update_pp"][512]-d["by_update_pp"][cut]
    return out


def summarize(base):
    p=base/"full/finished.json"
    train=load(p)
    done=load(base/"scores/finished.json")
    check(not train["failed"] and not done["failed"] and done["training"]==digest(p) and
          train["design"]==done["design"]==digest(DESIGN) and set(train["records"])==set(ORDER)
          and len(done["batches"])==64,"unfinished campaign")
    prior={k:historical(k) for k in REUSE}
    groups,rows,table={},{},[]
    for arm in (*REUSE,*ORDER):
        rows[arm]={}
        costs={}
        fresh_s=0.
        if arm in prior:
            r=prior[arm]
        else:
            path=base/"records"/f"{arm}-512.json"
            check(digest(path)==train["records"][arm],"changed record")
            r=training(path,arm)
        for u in STEPS:
            if arm in prior:
                batch,secs=old.evaluate(old.BASE,r,u)
            else:
                receipt=done["batches"][f"{arm}-{u}"]
                batch,secs=score(base,r,u,receipt,prior)
                if not receipt["reused"]:
                    fresh_s+=secs
            rows[arm][u]=batch
            costs[u]=secs
            for seed,v in batch.items():
                table.append(dict(method=arm,update=u,seed=seed,**v))
        groups[arm]=group(r,rows[arm],costs,fresh_s)
    check(len(table)==896,"missing rows")
    return dict(schema="rf.stage.summary.v1",groups=groups,paired=contrasts(groups,rows),
                reused_batches=sum(x["reused"] for x in done["batches"].values())),table


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path,help="folder with full, records and scores")
    p.add_argument("--write",action="store_true")
    a=p.parse_args()
    report,table=summarize(a.base)
    old.output(a.base,report,table,a.write)
    print("verified",len(report["groups"]),"methods",len(table),"policy evaluations")
