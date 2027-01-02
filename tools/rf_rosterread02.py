"""Check only signed V24 training and the contiguous prefix of finished independent E12 exams."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from collections import Counter
from datetime import datetime,timedelta,timezone

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools import rf_anchor02 as study,rf_wide_eval as scoring
from tools.rf_drift29 import receipt
from tools.rf_pool import read,sha,check
from tools.rf_reconcile26 import STEPS,score,signature


def accepted(records):
    """Never interpolate a confirmation over a missing, failed or single exam."""
    check(list(records)==list(STEPS[:len(records)]),"exam prefix")
    previous=set()
    confirmed={}
    results=[]
    for u,rows in records.items():
        check(len(rows)==24 and sorted(rows)==list(study.NEW[1]),"cohort")
        passing={s for s,q in rows.items() if score(q)}
        for s in passing&previous:
            confirmed.setdefault(s,u)
        results.append(dict(update=u,passed=len(passing),paired=len(previous&passing),
                            confirmed=len(confirmed),retained=len(confirmed.keys()&passing),
                            counts={k:sum(v[k] for v in rows.values()) for k in
                                    ("strict","fall","joint_limit","nonfinite","warnings")}))
        previous=passing
    return results,confirmed


def collect(base):
    d=base.resolve()/"roster02"
    reg=read(ROOT/"data/review02/roster02.json")
    check(sha(d/"plan.json")==reg["plan"] and read(d/"registration.json")==reg,"frozen roster")
    subjects=list(study.NEW[1])
    check(read(d/"state/V24.json")["state"]=="done","signed training required")
    tr=receipt(d,"V24")
    check(tr["job"]==reg["jobs"]["V24"] and tr["work"]==24*512*32*512 and
          tr["exact"] is None and not tr["compared_to_another_layout"],"first V3 run only")
    train=d/"runs/V24"
    f=train/"identities.json"
    check(sha(f)==tr["index"],"training identities")
    identities=read(f)
    worker=train/"workers/p0"
    end=read(worker/"complete.json")
    run=read(worker/"run.json")
    check(end["blocks_sha"]==sha(worker/"blocks.jsonl") and end["run_sha"]==sha(worker/"run.json")
          and run["method"]=="high" and run["mj"]==run["mjwarp"]=="4.0.0" and
          run["updates"]==512 and run["seeds"]==subjects and run["worlds"]==12288,"worker clock")
    ticks=[json.loads(z) for z in (worker/"blocks.jsonl").read_bytes().splitlines()]
    check(len(ticks)==512 and all(r["update"]==i and r["physics_per_lane"]==i*16384*100
                                  for i,r in enumerate(ticks,1)),"physics work")
    by_id={}
    totals=Counter()
    for s in map(str,subjects):
        x=identities[s]
        folder=worker/s
        own=read(folder/"start.json")
        summary=read(folder/"result.json")
        check(own["seed"]==int(s) and own["initial_sha256"]==x["initial"] and
              own["schedule_sha256"]==x["schedule"] and summary["training_complete"] and
              summary["optimizer_steps"]==16384,"input and optimizer clock")
        check(summary["deadline"] is None and not summary["wall_deadline_enabled"]
              and not summary["kill_on_conversation_end"],"background clock")
        check(end["log_sha"][s]==sha(folder/"progress.jsonl"),"progress changed")
        rows=[json.loads(z) for z in (folder/"progress.jsonl").read_bytes().splitlines()]
        check(len(rows)==len(x["trace"])==512,"all updates")
        indicators=Counter()
        for u,(v,h) in enumerate(zip(rows,x["trace"],strict=True),1):
            counts=[v[k] for k in ("update","policy_decisions","feedback_steps","physics_steps","optimizer_steps")]
            check(counts==[u,u*16384,u*163840,u*1638400,u*32] and
                  study.old.digest({key:v[key] for key in study.old.FIELDS})==h,"private step or metrics")
            indicators.update(v["counts"])
        check(dict(indicators)==summary["totals"],"training counters")
        totals.update(indicators)
        checks={}
        for u in STEPS:
            slot=folder/f"update-{u:06d}.pt"
            h=sha(slot)
            check(h==rows[u-1]["checkpoint"]["sha256"]==ticks[u-1]["checkpoint"][s]
                  ==tr["checkpoints"][s][str(u)] and len(x["snapshots"][str(u)])==9,"checkpoint binding")
            checks[str(u)]=h
        by_id[s]=dict(initial=x["initial"],schedule=x["schedule"],trace=signature(x["trace"]),
                      snapshots=signature(checks),model_signatures=signature(x["snapshots"]),
                      warnings=indicators["warn_any"],first_warning_update=next(
                          (v["update"] for v in rows if v["counts"]["warn_any"]),None))
    for field in ("initial","schedule"):
        check(len({v[field] for v in by_id.values()})==24,"duplicate start "+field)
    check({s:v["warnings"] for s,v in by_id.items()}==tr["warning_actions"],"warning ledger")
    events={}
    scores={}
    last=tr["started_worker"]+tr["train_s"]
    for u in STEPS:
        k=f"V24-u{u}"
        state=d/f"state/{k}.json"
        if not state.is_file() or read(state)["state"]!="done":
            break
        r=receipt(d,k)
        folder=d/"runs"/k
        raw=read(folder/"scores-rows.json")
        check(r["job"]==reg["jobs"][k] and r["raw"]==sha(folder/"scores-rows.json")
              and r["score_sha256"]==sha(folder/"scores.json") and r["returned"]>last,"signed score")
        check(len(raw["rows"])==72 and raw["worlds"]==27648 and raw["physics_steps"]==27648*60000 and
              raw["mjwarp"]=="4.0.0" and r["mode"]=="captured" and
              scoring.reduce(raw)==r["rows"],"independent evaluation")
        rows={v["seed"]:v for v in r["rows"]}
        check(sorted(rows)==subjects and all(v["update"]==u and
              v["checkpoint"]==tr["checkpoints"][str(s)][str(u)] for s,v in rows.items()),"actor selection")
        events[u]=rows
        last=r["returned"]
        scores[str(u)]=dict(raw=r["raw"],receipt=sha(d/f"receipts/{k}.json"),
                     judge_s=r["judge_s"],elapsed_s=last-tr["started"])
    history,found=accepted(events)
    finished=len(history)==8 and (d/"lanes-complete.json").is_file()
    if finished:
        final=receipt(d,"V24-report")
        check(final["n"]==len(found) and final["control"]==history[-1]["counts"],"full summary")
    return dict(as_of=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
                plan=reg["plan"],source=reg["source"],training_receipt=sha(d/"receipts/V24.json"),
                index=tr["index"],updates=512,by_id=by_id,decision_count=tr["work"],
                physics_steps=100*tr["work"],train_s=tr["train_s"],checks=len(subjects)*len(STEPS),
                verification_s=tr["verification_s"],warnings=sum(v["warnings"] for v in by_id.values()),
                training_counts=dict(totals),stop_on_chat_end=False,deadline=None,
                exams=scores,history=history,confirmed={str(s):u for s,u in found.items()},
                terminal=finished,formal_speedup=None,compared_to_another_layout=False,
                scope="First development V24 only. No old clock, quality denominator or cross-layout conclusion.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    a=p.parse_args()
    print(json.dumps(collect(a.root),ensure_ascii=False,sort_keys=True,allow_nan=False,indent=2))
