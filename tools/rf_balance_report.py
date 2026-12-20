"""Paired end-to-end controls and prospective forecast checks, with no selection by peak score."""
from pathlib import Path
import json
import numpy as np
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools.rf_world_state import check,digest,load
from tools.rf_behavior_snapshot import estimate
from robofidelity import balance20 as b


def paired(d,arm,ref):
    ids=sorted(set(d[arm])&set(d[ref]))
    check(len(ids)>=8 and all(d[arm][s]["initial"]==d[ref][s]["initial"] for s in ids),"matching")
    shifts={}
    for k,n in (("passed",960),("fall",1152),("before",960),("restart",960),("settle",960),("exchange",960),
                ("no_exchange_complete",960),("straight",320),("now",320),("lag30",320),
                ("severe",1),("attained",1),("confirmed",1)):
        shifts[k]=estimate([100*(d[arm][s][k]-d[ref][s][k])/n for s in ids])
    return shifts


def aggregate(root,blocks):
    design=load(root/"design.json")
    byarm={};timings={};waves={}
    for w in design["order"]:
        spec=design["waves"][w]
        if spec["cohort"]+1 not in blocks:continue
        name=w+".json"
        gate=load(root/"checks"/name)
        a=load(root/"analysis"/name)
        rec=load(root/"records"/name)
        v=load(root/"review"/name)
        check(gate["train"]==digest(root/"records"/name)==a["train"] and gate["review"]==digest(root/"review"/name)
              and gate["score"]==digest(root/"analysis"/name) and rec["design"]==digest(root/"design.json"),"receipt")
        waves[w]=digest(root/"checks"/name)
        arm=spec["arm"]
        timings.setdefault(arm,[]).append([a["training_s"],a["eval_s"]])
        for i,s in enumerate(spec["seeds"]):
            row=a["scores"]["512"]["rows"][str(s)]
            x=v["seeds"][str(s)]
            g=gate["gates"]["512"][str(s)]
            check(row["passed"]==g["strict"],"gate agreement")
            prior=x["forecast"]["384"]["error_pp"]
            roles=dict(zip(rec["roles"]["fields"],rec["roles"]["per_seed"][i],strict=True))
            byarm.setdefault(arm,{})[s]=dict(row,initial=rec["learners"][str(s)]["init"],
                confirmed=x["hits"] is not None,severe=row["passed"]<480,
                no_exchange_complete=g["no_exchange_complete"],complete=g["complete"],roles=roles,errors=prior)
    table={}
    for arm,rows in byarm.items():
        n=len(rows)
        counts=lambda k:sum(v[k] for v in rows.values())
        table[arm]=dict(n=n,success_pct=100*counts("passed")/(n*960),falls_pct=100*counts("fall")/(n*1152),
           no_exchange_among_complete_pct=100*counts("no_exchange_complete")/max(counts("complete"),1),
           complete=counts("complete"),zero=sum(v["passed"]==0 for v in rows.values()),
           severe=counts("severe"),confirmed=counts("confirmed"),attained=counts("attained"),
           per_wave_seconds=timings[arm],warnings=counts("warnings"),
           roles={k:sum(v["roles"][k] for v in rows.values())/n for k in next(iter(rows.values()))["roles"]})
    pairs={}
    for arm in byarm:
        if arm=="high":continue
        for ref in (arm[:2]+"event",arm[:2]+"random","high","N_full" if arm.startswith("N_") else "L_full"):
            if ref!=arm and ref in byarm:pairs[arm+"-vs-"+ref]=paired(byarm,arm,ref)
    ids=sorted(set.intersection(*(set(rows) for rows in byarm.values())))
    diagnostics={}
    for i,key in enumerate(("passed","fall","unfinished","before","settle","restart","exchange")):
        mae={m:[float(np.mean([d[s]["errors"][m][i] for d in byarm.values()])) for s in ids]
             for m in ("body_history","body_physics","carry")}
        diagnostics[key]=dict(mean_pp={k:float(np.mean(v)) for k,v in mae.items()},
                      difference=estimate(np.subtract(mae["body_physics"],mae["body_history"])))
    return dict(blocks=blocks,design=digest(root/"design.json"),source=digest(__file__),waves=waves,
        paired=pairs,summary=table,records=byarm,mae384=diagnostics,
        timing="shared GPU, descriptive only",unit="training seed",uncertainty="paired seed percentile bootstrap, 20000")
