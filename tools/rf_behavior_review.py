"""Score blind behavior forecasts separately from paired control quality and full costs."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import statistics as ss
import sys
import time
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools")]
from tools.rf_world_state import check,load,digest,save
from tools.rf_behavior_campaign import label,LANDMARKS,POINTS
from tools.rf_six_report import first_pair
from tools.rf_behavior_eval import summarize


def zipfiles(root,files,out):
    if not out.exists():
        tmp=out.with_suffix(".pending")
        with zipfile.ZipFile(tmp,"x") as z:
            for f in files:
                check(not (root/f).is_symlink() and (root/f).is_file(),"invalid artifact")
                z.writestr(zipfile.ZipInfo(f),(root/f).read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
        tmp.replace(out)
    with zipfile.ZipFile(out) as z:
        check(z.namelist()==files and all(z.read(k)==(root/k).read_bytes() for k in files),"bundle")
    manifest=out.with_suffix(".json")
    row=dict(name=out.name,bytes=out.stat().st_size,sha256=digest(out),files=len(files))
    if not manifest.exists():save(manifest,row)
    check(load(manifest)==row,"digest")
    return row


def truth(row):
    return [row["passed"]/960,row["fall"]/1152,*[row[k]/960 for k in ("unfinished","before","settle","restart","exchange")]]


def review(root,w):
    result=load(root/"analysis"/(w+".json"))
    rfile=root/"records"/(w+".json")
    record=load(rfile)
    check(result["train"]==digest(rfile),"record")
    scores=result["scores"]
    files=["analysis/"+w+".json","records/"+w+".json"]
    cumulative={}
    paid=0.
    for u in POINTS:
        stem=f"scores/{w}-{u}"
        p=root/(stem+".json")
        tm=root/(stem+".time")
        entry=scores[str(u)]
        check(digest(p)==entry["score"] and digest(tm)==entry["timer"],"scores")
        rows=summarize(load(p),record,u)
        check({str(k):v for k,v in rows.items()}==entry["rows"],"independent scoring")
        paid+=entry["seconds"]
        cumulative[u]=paid+(record["timing"][str(u)] if u<512 else result["training_s"])
        files.extend([stem+".json",stem+".time"])
    scored={}
    for seed in map(str,record["seeds"]):
        series={u:scores[str(u)]["rows"][seed] for u in POINTS}
        hit=first_pair({u:q["attained"] for u,q in series.items()})
        target=truth(series[512])
        forecast={}
        for u in LANDMARKS:
            f=record["forecasts"][str(u)]
            check(f["created"]<=record["clock"]["ended"] and u<=f["at_update"]<512,"post hoc forecast")
            preds=f["rows"][seed]["estimates"]
            errors={m:[100*abs(a-b) for a,b in zip(target,est,strict=True)] for m,est in preds.items()}
            errors["carry"]=[100*abs(a-b) for a,b in zip(target,truth(series[u]),strict=True)]
            forecast[str(u)]=dict(error_pp=errors,pred=preds,current=truth(series[u]),
                drop_from_current=series[u]["passed"]-series[512]["passed"]>19.2)
        scored[seed]=dict(final=target,forecast=forecast,hits=hit,confirmed_s=cumulative[hit[1]] if hit else None,
                          first_s=cumulative[hit[0]] if hit else None)
    item=dict(wave=w,arm=record["method"],cohort=record["cohort"],seeds=scored,train_s=result["training_s"],
        cost_s=cumulative[512],confirmed=sum(x["hits"] is not None for x in scored.values()),source=digest(__file__))
    view=root/"evaluation/records"/rfile.name
    if view.is_file():
        converted=load(view)
        conversion=converted["conversion"]
        check(conversion["original"]==digest(rfile) and conversion["updates"]==512 and
              converted==dict(record,physics=512*record["physics"],conversion=conversion),"receipt mapping")
        item.update(receipt_conversion=conversion,evaluation_record=digest(view))
    folder=root/"review"
    output=folder/(w+".json")
    if not output.exists():save(output,item)
    check(load(output)==item,"repeat summary")
    zipfiles(root,[*files,"review/"+w+".json"],root/"bundles"/(w+"-eval.zip"))
    return item


def paired(left,right):
    check(set(left["seeds"])==set(right["seeds"]) and left["cohort"]==right["cohort"],"matching")
    deltas=[]
    for seed,x in left["seeds"].items():
        ctrl=right["seeds"][seed]
        a=x["forecast"]["384"];b=ctrl["forecast"]["384"]
        gap=ctrl["final"][0]-x["final"][0]
        pred={k:100*(b["pred"][k][0]-v[0]) for k,v in a["pred"].items()}
        deltas.append(dict(seed=int(seed),success_loss_pp=100*gap,fall_increase_pp=100*(x["final"][1]-ctrl["final"][1]),
                           predicted_loss_pp=pred,exceeds_bound=gap>.02))
    return dict(left=left["wave"],right=right["wave"],seeds=deltas,
         mean_loss_pp=ss.mean(d["success_loss_pp"] for d in deltas),
         mean_fall_pp=ss.mean(d["fall_increase_pp"] for d in deltas),
         train_saving_pct=100*(1-left["train_s"]/right["train_s"]),
         cost_saving_pct=100*(1-left["cost_s"]/right["cost_s"]))


def cohort(root,i,arms,records):
    by_arm={k:records[label(i,k)] for k in arms}
    comparisons={}
    for arm in arms:
        if arm=="high":continue
        refs=["high"]
        if arm.startswith(("L_","N_")) and arm.split("_")[1] in ("outcome","guard"):
            refs.extend(arm[0]+"_"+r for r in ("random","td","event"))
        for b in refs:
            comparisons[arm+"-vs-"+b]=paired(by_arm[arm],by_arm[b])
    scores=[v["forecast"]["384"]["error_pp"] for record in by_arm.values() for v in record["seeds"].values()]
    forecast={m:[ss.mean(row[m][j] for row in scores) for j in range(7)] for m in scores[0]}
    return dict(block=i+1,phase="screen" if i<2 else "confirm" if i<6 else "extra",
              comparisons=comparisons,forecast_mae_pp=forecast,source=digest(__file__))


def follow(root,rcfile=None,supplement=None):
    (root/"review").mkdir(exist_ok=True)
    plan=load(root/"design.json")
    records={};blocks={}
    while True:
        for p in sorted((root/"analysis").glob("*.json")):
            if p.stem in records or p.stem not in plan["waves"]:continue
            # Analysis files are written once after all eight checkpoints.
            try:load(p)
            except json.JSONDecodeError:continue
            records[p.stem]=review(root,p.stem)
            print("verified",p.stem,len(records),time.time(),flush=True)
        for p in sorted((root/"plan").glob("c*.json")):
            if p.stem in blocks:continue
            try:d=load(p)
            except json.JSONDecodeError:continue
            if all(label(d["cohort"],k) in records for k in d["arms"]):
                b=cohort(root,d["cohort"],d["arms"],records)
                out=root/"review"/p.name
                if not out.exists():save(out,b)
                check(load(out)==b,"cohort")
                blocks[p.stem]=digest(out)
        rc=rcfile or root.parent/"log/rfb_long.rc"
        if rc.exists() and rc.stat().st_size:
            check(int(rc.read_text())==0,"training queue failure; inspect the original logs")
            complete=load(root/"finished.json")
            if set(complete["waves"])!=set(records):
                time.sleep(2)
                continue
            extra=supplement() if supplement else {}
            save(root/"review/complete.json",dict(blocks=blocks,verified=sorted(records),end=digest(root/"finished.json"),**extra))
            return
        if time.time()>plan["latest_planned"]+86400:raise TimeoutError("review time")
        time.sleep(45)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--inputs",action="store_true")
    a=p.parse_args()
    if a.inputs:
        files=["calibration.json","preflight.json","historical.json","design.json","checks/prior-512.json",
            "checks/prior-eval.json","checks/local-val.json","checks/split.json","checks/tolerance.json",
            "models/local.json","models/forecast.json","models/historical-features.json"]
        for k,v in sorted(load(a.root/"calibration.json")["records"].items()):
            j="calibration/"+k+".json";n="calibration/"+k+".npz"
            check(v==digest(a.root/j) and load(a.root/j)["output"]==digest(a.root/n),"label")
            files.extend([j,n])
        print(zipfiles(a.root,files,a.root/"bundles/behavior-inputs.zip"))
    else:follow(a.root)
