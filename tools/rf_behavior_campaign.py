"""Fresh full-scale behavior study: balanced discovery, confirmation, and a bounded time budget."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import statistics as ss
import subprocess
import sys
import time
import traceback
from datetime import datetime,timezone,timedelta

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools.rf_world_state import check,load,save,digest
from tools.rf_behavior_audit import POINTS,LANDMARKS,ident,SHORT
from tools import rf_behavior_eval as evaluation
from robofidelity.behavior import RULES,ARMS,AXES

TZ=timezone(timedelta(hours=8))
START=941001
TARGET=datetime(2026,12,21,22,tzinfo=TZ).timestamp()
LIMIT=datetime(2026,12,22,10,tzinfo=TZ).timestamp()
DISCOVERY=("high","N_event","L_outcome","loose","L_random","N_guard","L_td",
           "N_td","L_guard","N_random","coarse","N_outcome","L_event")
ORDER=(512,448,384,256,128,320,192,64)
SCRIPTS=("tools/rf_behavior_train.py","tools/rf_behavior_gpu.py","tools/rf_behavior_forecast.py",
         "tools/rf_behavior_audit.py","tools/rf_behavior_eval.py","tools/rf_behavior_campaign.py",
         "tools/rf_six_train.py","tools/rf_six_evaluate.py","tools/rf_long_eval.py",
         "tools/rf_six_report.py","robofidelity/rf_train.py","robofidelity/behavior.py",
         "scripts/p08/v3_many.py","scripts/p08/fast_vector.py")
NORMAL_EVAL=1150.


def label(c,k):return f"c{c+1:02d}-{k}"


def seeds(c):
    return list(range(START+c*8,START+(c+1)*8))


def ordered(c,arms):
    base=DISCOVERY if c%2==0 else DISCOVERY[::-1]
    keys=[a for a in base if a in arms]
    offset=(c//2*3)%len(keys)
    return keys[offset:]+keys[:offset]


def estimate(preflight,arm):
    source=("L_outcome" if arm.startswith("L_") else "coarse" if arm=="coarse" else
            "N_outcome" if arm.startswith("N_") or arm=="loose" else "high")
    v=preflight["pilot"][source]["seconds_per_update"]
    return 512*v+16


def prepare(root):
    check(set(DISCOVERY)==set(ARMS) and len(set(ORDER))==8,"arms")
    proof=load(root/"preflight.json")
    check(load(root/"checks/prior-eval.json")["verified"],"E12 replay")
    check(proof["forecast"]==digest(root/"models/forecast.json") and
          proof["model"]==digest(root/"models/local.json"),"predictor")
    waves={label(c,k):dict(cohort=c,arm=k,seeds=seeds(c),stage="screen" if c<2 else "confirmation" if c<6 else "extra")
           for c in range(8) for k in ARMS}
    ids=[s for c in range(8) for s in seeds(c)]
    check(len(set(ids))==64 and not set(ids).intersection(SHORT),"replicated seeds")
    old_seeds={int(k) for v in load(root/"historical.json")["prior"].values() for k in v["cases"]}
    check(set(ids).isdisjoint(old_seeds) and set(ids).isdisjoint(range(8011,8017)),"old seed")
    data=dict(schema="rf.behavior.design.v1",worlds_per_policy=512,policies=8,worlds=4096,updates=512,
          rollout=32,minibatch=2048,epochs=4,fine=128,forecast_points=LANDMARKS,primary_forecast=384,
          main="N",secondary="L",eval_points=ORDER,programs={p:digest(ROOT/p) for p in SCRIPTS},
          local=proof["model"],forecast=proof["forecast"],prior=digest(root/"historical.json"),
          preflight=digest(root/"preflight.json"),replay=digest(root/"checks/prior-eval.json"),
          discovery_arms=DISCOVERY,screen=2,confirmation=4,max_blocks=8,waves=waves,
          earliest_target=TARGET,latest_planned=LIMIT,training_s={m:estimate(proof,m) for m in ARMS},
          eval_s=NORMAL_EVAL,starts=time.time(),screening="paired screening, then fresh confirmation",
          criterion=dict(passed=816,each=256,falls=11,consecutive=2,noninferior_pp=2,goal_pct=15))
    save(root/"design.json",data)
    return data


def clock():
    return datetime.now(TZ).isoformat(timespec="seconds")


def pins(root,plan):
    check(all(digest(ROOT/p)==h for p,h in plan["programs"].items()),"training or evaluation code changed")
    check(plan["local"]==digest(root/"models/local.json") and plan["forecast"]==digest(root/"models/forecast.json")
          and plan["preflight"]==digest(root/"preflight.json"),"model changed")


def cpu(script,*args):
    subprocess.run([sys.executable,"-u","-B",str(ROOT/"tools"/script),*map(str,args)],
                   env=dict(os.environ,CUDA_VISIBLE_DEVICES="-1"),check=True)


def train(root,w,plan):
    desc=plan["waves"][w]
    folder=root/"run"/w
    record=root/"records"/(w+".json")
    timing=root/"log"/(w+".time")
    if not record.is_file():
        if not timing.is_file():
            check(not folder.exists(),"unverified partial run "+w)
            cmd=[sys.executable,"-B","-u",str(ROOT/"tools/rf_behavior_train.py"),str(root),desc["arm"],
                 str(folder),"--cohort",str(desc["cohort"]),"--seeds",*map(str,desc["seeds"])]
            print(clock(),"start",w,flush=True)
            start=time.time();mono=time.monotonic()
            with (root/"log"/(w+".log")).open("xb") as f:
                job=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT)
                issued=set();checked=False
                try:
                    while job.poll() is None:
                        if (folder/"live.json").exists():
                            u=load(folder/"live.json")["update"]
                            if not checked:
                                run=load(folder/"run.json")
                                check(run["seeds"]==desc["seeds"] and run["updates"]==512 and
                                      run["worlds"]==4096 and run["method"]==desc["arm"],"launch parameters")
                                if desc["arm"]!=load(root/"plan"/f'c{desc["cohort"]+1:02d}.json')["arms"][0]:
                                    first=load(root/"plan"/f'c{desc["cohort"]+1:02d}.json')["arms"][0]
                                    ref=root/"run"/label(desc["cohort"],first)
                                    for s in map(str,desc["seeds"]):
                                        check(ident(ref/s)==ident(folder/s),"unmatched starts")
                                checked=True
                            for k in LANDMARKS:
                                if u>=k and k not in issued:
                                    output=folder/f"forecast-{k}.json"
                                    cpu("rf_behavior_forecast.py",root,"--issue",folder,"--step",k,"--out",output)
                                    issued.add(k)
                                    print(clock(),"prediction",w,k,digest(output),flush=True)
                        try:job.wait(timeout=4)
                        except subprocess.TimeoutExpired:pass
                except BaseException:
                    if job.poll() is None:
                        job.terminate();job.wait(timeout=60)
                    raise
            save(timing,dict(wave=w,started=start,ended=time.time(),wall_s=time.monotonic()-mono,
                             rc=job.returncode,issued=sorted(issued),source=digest(__file__)))
        receipt=load(timing)
        check(receipt["rc"]==0 and receipt["issued"]==list(LANDMARKS),"training or predictions incomplete")
        cpu("rf_behavior_audit.py",root,"--wave",w)
    data=load(record)
    check(data["method"]==desc["arm"] and data["seeds"]==desc["seeds"] and data["design"]==digest(root/"design.json")
          and data["run"]==digest(folder/"run.json") and data["evidence"]==digest(folder/"complete.json")
          and data["archive"]["sha256"]==digest(root/"bundles"/(w+".tar.zst")),"audit")
    print(clock(),"training verified",w,round(data["clock"]["wall_s"],2),flush=True)
    return data


def evaluate(root,w,record,u):
    name=f"{w}-{u}"
    folder=root/"scores"
    out=folder/(name+".json")
    clockfile=folder/(name+".time")
    if not clockfile.is_file():
        check(not out.exists(),"partial evaluation")
        print(clock(),"evaluate",name,flush=True)
        with (root/"log"/(name+".log")).open("xb") as f:
            begin=time.time();t0=time.monotonic()
            rc=subprocess.call([sys.executable,"-B","-u",str(ROOT/"tools/rf_behavior_eval.py"),str(root),w,str(u)],
                               stdout=f,stderr=subprocess.STDOUT)
        check(rc==0,"score process "+name)
        save(clockfile,dict(wave=w,step=u,started=begin,finished=time.time(),seconds=time.monotonic()-t0,
                            rc=rc,source=digest(evaluation.__file__),score=digest(out)))
    t=load(clockfile)
    check(t["source"]==digest(evaluation.__file__) and t["rc"]==0 and t["score"]==digest(out)
          and t["started"]>=record["clock"]["ended"],"evaluation binding")
    rows=evaluation.summarize(load(out),record,u)
    check(sum(x["nonfinite"] for x in rows.values())==0,"non-finite evaluation")
    return dict(timer=digest(clockfile),score=t["score"],seconds=t["seconds"],rows=rows)


def run_wave(root,w,plan):
    dest=root/"analysis"/(w+".json")
    pins(root,plan)
    rec=train(root,w,plan)
    for other in (root/"records").glob(w[:4]+"*.json"):
        if other.stem==w:continue
        y=load(other)
        check(all(v["init"]==y["learners"][s]["init"] for s,v in rec["learners"].items()),"start drift")
        if rec["method"] not in ENDPOINTS and y["method"] not in ENDPOINTS and rec["method"][0]==y["method"][0]:
            check(rec["masks"]!=y["masks"],"duplicate policy allocation")
    results={str(u):evaluate(root,w,rec,u) for u in ORDER}
    last=results["512"]["rows"]
    y=dict(wave=w,arm=rec["method"],cohort=rec["cohort"],train=digest(root/"records"/(w+".json")),
           training_s=rec["clock"]["wall_s"],eval_s=sum(r["seconds"] for r in results.values()),
           scores=results,pass_rate=sum(v["passed"] for v in last.values())/7680.,
           fall_rate=sum(v["fall"] for v in last.values())/9216.,final_hits=sum(v["attained"] for v in last.values()))
    if not dest.exists():save(dest,y)
    check(load(dest)==json.loads(json.dumps(y)),"summary")
    print(clock(),"wave complete",w,y["pass_rate"],y["fall_rate"],flush=True)
    return load(dest)


def screen(scores):
    """Use only the first two blocks. No winner changes after the confirmation split."""
    def mean(arm,field):
        return ss.mean(scores[label(c,arm)][field] for c in (0,1))
    if mean("high","pass_rate")<.30 or mean("high","fall_rate")>.50:
        return dict(keep=[],reason="reference not viable")
    retained=[];details={}
    for axis in AXES:
        m=lambda k:axis+"_"+k
        r=mean(m("random"),"pass_rate");rf=mean(m("random"),"fall_rate")
        viable=[]
        for k in ("outcome","guard"):
            a=m(k);success=mean(a,"pass_rate");fall=mean(a,"fall_rate")
            # Do not continue collapsed or clearly dominated selectors. At small n a paired tie
            # is worth confirming, but neither a catastrophic failure nor a material loss is.
            keep=(success>=.25 and fall<=.55 and
                  ((success>=r-.03 and fall<=rf+.05) or (success>=r+.05 and fall<=rf+.10)
                   or (success>=r-.07 and fall<=rf-.05)))
            def paired(alg,c):
                return scores[label(c,alg)]["scores"]["512"]["rows"]
            def losses(other):
                count=0
                for c in (0,1):
                    x,y=paired(a,c),paired(other,c)
                    # Scores loaded from disk use string seed keys.
                    for seed in x:
                        v=x[seed];w=y[seed]
                        if v["passed"]<w["passed"] and v["fall"]>=w["fall"]:count+=1
                return count
            dominated=[m(rule) for rule in ("event","td")
                       if success+.08<mean(m(rule),"pass_rate") and fall>=mean(m(rule),"fall_rate")
                       and losses(m(rule))>=12]
            keep=keep and not dominated
            details[a]=dict(success=success,fall=fall,random=r,random_fall=rf,eligible=keep,dominated=dominated)
            if keep:viable.append(a)
        if viable:
            retained.extend([m(k) for k in ("random","event","td")])
            retained.extend(viable)
    return dict(keep=["high",*retained] if retained else [],details=details,
                reason="fresh matched validation" if retained else "no eligible treatment")


def cost(plan,scores,arm):
    observations=[v["training_s"]+v["eval_s"] for v in scores.values() if v["arm"]==arm]
    return (ss.mean(observations) if observations else plan["training_s"][arm]+plan["eval_s"])+15


def next_block(c,plan,scores,now):
    if c<2:arms=list(ARMS)
    else:
        selection=screen(scores)
        arms=selection["keep"]
        if not arms:return [],selection["reason"]
        if c>=6 and now>=plan["earliest_target"]:return [],"planned validation reached"
    pred=sum(cost(plan,scores,a) for a in arms)
    if now+1.035*pred+1500>plan["latest_planned"]:
        return [],"insufficient time for another full matched block"
    return ordered(c,arms),"screen" if c<2 else "confirm" if c<6 else "extra independent precision"


def campaign(root):
    plan=load(root/"design.json")
    pins(root,plan)
    scores={}
    reason="predeclared maximum"
    for c in range(8):
        out=root/"plan"/f"c{c+1:02d}.json"
        if c==2 and not (root/"screen.json").exists():save(root/"screen.json",screen(scores))
        if not out.is_file():
            arms,why=next_block(c,plan,scores,time.time())
            if not arms:
                reason=why;break
            save(out,dict(cohort=c,arms=arms,reason=why,seeds=seeds(c),started=time.time(),
                          estimated_s=sum(cost(plan,scores,a) for a in arms)))
        entry=load(out)
        arms=entry["arms"]
        check(arms==ordered(c,ARMS if c<2 else screen(scores)["keep"]) and entry["seeds"]==seeds(c),"changed block")
        for arm in arms:
            w=label(c,arm)
            if (root/"analysis"/(w+".json")).is_file():
                scores[w]=load(root/"analysis"/(w+".json"))
            else:scores[w]=run_wave(root,w,plan)
            if arm=="high" and (scores[w]["pass_rate"]<.02 or scores[w]["fall_rate"]>.95):
                raise RuntimeError("reference collapse")
    save(root/"finished.json",dict(design=digest(root/"design.json"),finished=time.time(),reason=reason,
         waves={k:digest(root/"analysis"/(k+".json")) for k in scores}))
    print(clock(),"finished",len(scores),reason,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("--prepare",action="store_true")
    a=cli.parse_args()
    check(__debug__ and os.getenv("CODEX_HOOK")=="0" and not os.getenv("W61_SLOTS"),"isolated")
    root=a.root.resolve()
    (root/"plan").mkdir(exist_ok=True)
    if a.prepare:prepare(root)
    else:campaign(root)
