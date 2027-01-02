"""Audit the three measured layouts of one algorithm. Use the source deployment or a verified restore."""
from __future__ import annotations

import csv
from pathlib import Path
from statistics import mean
import sys
import json
import argparse

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools import rf_lean02 as run,rf_finish28 as timebase
from tools.rf_drift29 import receipt
from tools.rf_pool import read,check,sha
from tools.rf_reconcile26 import STEPS


def sampled(d,key):
    state=read(d/f"state/{key}.json")
    start,stop=[timebase.seconds(state[k]) for k in ("began","ended")]
    with (d/"usage.csv").open() as f:
        rows=[r for r in csv.DictReader(f) if start<timebase.seconds(r["at"])<stop and r["gpu_percent"]]
    return dict(count=len(rows),columns={k:dict(mean=mean(float(r[k]) for r in rows),
                max=max(float(r[k]) for r in rows)) for k in ("gpu_percent","gpu_mib","watt","load1")} if rows else {})


def arm(base,k,threshold):
    d=base/"lean02"
    src=base/"anchor30"
    t=receipt(d,k)
    q=receipt(d,k+"-report")
    rebuilt=json.loads(json.dumps(run.outcome(d,q["job"]),allow_nan=False))
    check(all(q[v]==r for v,r in rebuilt.items()) and q["identity_match"]["eligible"] and
          not q["panel_differences"] and q["first_use_reference_s"]==0.,"matched training")
    rows={}
    for u in STEPS:
        label=f"{k}-u{u}"
        e=receipt(d,label)
        target=receipt(src,"signal-u"+str(u))
        root=d/"runs"/label
        f=root/"scores.json"
        x=read(f)
        check(sha(f)==e["score_sha256"] and x["raw"]==target["raw"]==e["raw"]==sha(root/"scores-rows.json")
              and len(x["rows"])==24 and len(read(root/"scores-rows.json")["rows"])==72,"raw identity")
        check(e["rows"]==x["rows"] and e["mode"]=="captured","actual verdicts")
        rows[str(u)]=dict(original=target["raw"],measured=e["raw"],seconds=e["seconds"],
                           returned=e["returned"],metrics={v:x[v] for v in
                           ("loop_s","post_s","elapsed_s","before_scoring_s","peak_torch_bytes")},
                           samples=sampled(d,label))
    b=threshold["B1"]
    gap=b["control"]["strict"]-(24*960*2)//100-q["control"]["strict"]
    falls=q["control"]["fall"]-b["control"]["fall"]
    check(q["online_with_setup"] is not None and
          abs((q["online_with_setup"]+t["started"])-rows["448"]["returned"])<1e-5,"first six")
    fields=("n","retained","history","t6","wall_s","train_s","judge_s","rate","online_with_setup",
            "with_validation_s","pilot_and_build_s","control","identity_match","panel_differences",
            "selector_s","transfer","first_use_reference_s")
    result={f:q[f] for f in fields}
    return dict(**result,report=sha(d/f"receipts/{k}-report.json"),started=t["started"],raw=rows,
                train_digest=t["trace"],phase_s=t["phases"],replay=t["replays"],high=t["high"],work=t["work"],
                samples=sampled(d,k),strict_gap=max(0,gap),excess_falls=max(0,falls),
                peak_torch=t["peak_torch_bytes"],time_only=threshold["B0"]["t6"]/q["online_with_setup"],
                audit_cost=receipt(d,"compile")["seconds"],matched_speedup=None)


def compare(actual):
    check(set(actual)==set(run.NAMES),"three layouts")
    for row in actual.values():
        for field in ("n","retained","history","control","high","work","replay"):
            check(actual["direct"][field]==row[field],"mismatch "+field)
        check(row["strict_gap"]>0 and row["excess_falls"]>0 and row["matched_speedup"] is None,
              "preserve original negative result")
    out={}
    for a,b in (("dynamic","waves"),("dynamic","direct"),("waves","direct")):
        out[a+"-vs-"+b]={k:dict(delta_s=actual[a][k]-actual[b][k],saving=1-actual[a][k]/actual[b][k])
            for k in ("train_s","online_with_setup","with_validation_s","wall_s")}
    return out


def collect(base):
    d=base/"lean02"
    reg=read(d/"registration.json")
    end=read(d/"lanes-complete.json")
    check(reg["plan"]==sha(d/"plan.json")==end["plan"] and
          reg==read(ROOT/"data/review02/lean02.json") and set(end["states"].values())=={"done"},
          "signed terminal")
    threshold=read(d/"repo/data/review28/v24.json")["cases"]
    actual={k:arm(base,k,threshold) for k in run.NAMES}
    t=receipt(base/"anchor30","signal")
    r=receipt(base/"anchor30","signal-report")
    return dict(plan=reg["plan"],source=reg["source"],actual=actual,comparisons=compare(actual),
                old=dict(plan=t["plan"],train_s=t["train_s"],phase_s=t["phases"],selector_s=t["selector_ms"]/1000,
                         online_s=r["screen"]["online"]["elapsed"],replay=t["replays"],high=t["high"],work=t["work"]),
                formal_speedup=None,scope="Old 24 Go2 identities, fixed quota, unchanged policy. No quality credit.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    a=p.parse_args()
    print(json.dumps(collect(a.root),sort_keys=True,indent=2,allow_nan=False))
