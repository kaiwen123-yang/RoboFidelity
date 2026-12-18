"""Read-only supplementary diagnostics. No training or candidate selection by test results."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
import itertools
import json
import math
import statistics as ss
import zipfile
import hashlib

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools")]
from tools.rf_gain_report import BASE,ARM,NEW,TEST,STARTS,read_bundle,load,save,check,digest,key,bits,rms
from tools import rf_gain_exact as ex
from tools import rf_gain_transfer as tr


def sha(b):return hashlib.sha256(b).hexdigest()


def archive(folder,kind):
    name="gain-"+kind
    meta=load(BASE/"bundles"/(name+".json"))
    file=folder/(name+".zip")
    check(file.stat().st_size==meta["size"] and digest(file)==meta["sha256"],"corrupt "+name)
    z=zipfile.ZipFile(file)
    check(len(z.namelist())==len(set(z.namelist()))==meta["files"],"member count")
    return z


def rank_range(values,i):
    return [1+sum(b<values[i] for b in values),sum(b<=values[i] for b in values)]


def exhaustive(folder):
    source=read_bundle(folder,"evaluation")
    ids=list(itertools.combinations(range(16),4))
    labels=[sum(1<<(15-i) for i in group) for group in ids]
    check(len(ids)==1820,"combinations")
    orders=source["design.json"]["test_orders"]
    report={}
    with archive(folder,"exact") as z:
        index=json.loads(z.read("exact.json"))
        check(index==load(BASE/"exact.json") and not index["failed"] and len(index["records"])==16,"receipt")
        for axis in ("N","L"):
            for u in ex.CASES:
                case=key(ex.SEED,u,ex.PANEL)
                base=source[f"score/{case}.json"]
                saved=next(row for row in base["blocks"] if row["axis"]==axis and row["start"]==ex.WINDOW)
                choices=None;table={}
                for j in range(ex.SHARDS):
                    k=ex.name(u,axis,j)
                    raw=z.read("exact/"+k+".json")
                    row=json.loads(raw)
                    check(index["records"][k]==sha(raw) and row["orders"]==orders and
                        row["model"]==digest(BASE/"models/gain.json") and row["source"]==digest(ex.__file__)
                        and row["receipt"]==base["receipt"] and row["tick"]==ex.TICK and row["window"]==ex.WINDOW
                        and row["home"]==saved["whole"]["rnd0"] and (row["seed"],row["update"],row["panel"],
                        row["axis"],row["shard"])==(ex.SEED,u,ex.PANEL,axis,j),"fixed case")
                    if choices is None:choices=row["choices"]
                    check(row["choices"]==choices and len(row["profiles"])==6,"forecast consistency")
                    for ordinal in range(j,len(ids),ex.SHARDS):
                        table[ordinal]=[d[str(ordinal)][0] for d in row["profiles"]]
                home=choices["base"]
                check(len(table)==len(ids) and labels[home]==bits(saved["whole"]["rnd0"])[ex.TICK],"parent")
                check(table[home]==[r["metrics"]["rnd0"][0] for r in saved["orders"]],"different background")
                mean=[ss.mean(table[i]) for i in range(len(ids))]
                left=[ss.mean(table[i][:3]) for i in range(len(ids))]
                right=[ss.mean(table[i][3:]) for i in range(len(ids))]
                singles=[k for k in table if (labels[k]^labels[home]).bit_count()==2]
                check(len(singles)==48,"neighbours")
                best=min(table,key=lambda k:mean[k])
                who={**choices,"offline_best":best,"best_single":min(singles,key=lambda k:mean[k]),
                     "best_first3":min(table,key=lambda k:left[k]),"best_last3":min(table,key=lambda k:right[k])}
                outcomes={}
                for k,i in who.items():
                    outcomes[k]=dict(indices=list(ids[i]),rms_pct=rms(table[i]),rank=rank_range(mean,i),
                        first_rank=rank_range(left,i),last_rank=rank_range(right,i),by_order=table[i])
                report[f"{axis}-{u}"]=dict(median_rms_pct=100*math.sqrt(ss.median(mean)),unique_values=len(set(mean)),
                          better_than_home=sum(d<mean[home] for d in mean),outcomes=outcomes)
    return report


def replication(folder):
    cfg=load(BASE/"transfer.json")
    plan=load(BASE/"design.json")
    check(cfg["base"]==digest(BASE/"design.json") and cfg["model"]==digest(BASE/"models/gain.json")
          and cfg["original"]==digest(ROOT/"data/rf_long_eval/inputs.json")
          and not set(cfg["test_orders"])&set(plan["test_orders"]+plan["fit_orders"]),"independent tests")
    data={"N":[],"L":[]}
    with archive(folder,"transfer") as z:
        idx=json.loads(z.read("finished.json"))
        check(idx==load(BASE/"transfer-finished.json") and not idx["failed"] and
              sha(z.read("design.json"))==idx["design"]==digest(BASE/"transfer.json"),"incomplete")
        for s in tr.SEEDS:
            name=key(s,512,4)
            raw=z.read(f"score/{name}.json")
            r=json.loads(raw)
            receipt=z.read(f"receipts/{name}.json")
            p=json.loads(receipt)
            check(idx["records"][str(s)]==sha(raw) and r["receipt"]==sha(receipt)
                  and r["source"]==digest(tr.__file__) and r["model"]==cfg["model"] and
                  r["design"]==idx["design"] and p["design"]==idx["design"] and
                  p["checkpoint"]==cfg["checkpoints"][str(s)]["512"] and
                  p["file"]==sha(z.read(f"raw/{name}.npz")) and not p["warnings"] and not p["trial"]
                  and (r["seed"],r["panel"],r["update"])==(s,4,512),"transfer artifact")
            check([(b["start"],b["axis"]) for b in r["blocks"]]==[(i,k) for i in STARTS for k in ("L","N")],"window")
            for row in r["blocks"]:
                check(row["prefix_check"]==13 and [a["order"] for a in row["orders"]]==cfg["test_orders"],"orders")
                for encoded in row["whole"].values():bits(encoded)
                check(set(row["whole"])==set(ARM)-{"high","low"},"methods")
                costs={m:[a["metrics"][m][0] for a in row["orders"]] for m in ARM}
                costs["random"]=[ss.mean(costs["rnd"+str(i)][j] for i in range(4)) for j in range(6)]
                data[row["axis"]].append((s,costs))
    results={}
    for axis,rows in data.items():
        check(len(rows)==30,"cross-policy size")
        out={}
        for k in (*ARM,"random"):
            out[k]=dict(mean_d=ss.mean(ss.mean(w[k]) for _,w in rows),median_rms_pct=ss.median(rms(w[k]) for _,w in rows))
            for b in ("event","td","random"):
                d=[rms(w[k])-rms(w[b]) for _,w in rows]
                wins=sum(v<0 for v in d)
                by_seed={str(seed):ss.median(y for (s,_),y in zip(rows,d) if s==seed) for seed in tr.SEEDS}
                out[k][b]=dict(wins=wins,losses=sum(y>0 for y in d),median_diff_pp=ss.median(d),by_seed=by_seed)
        results[axis]=out
    return results


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("job",choices=("enumeration","replication"))
    p.add_argument("--write",action="store_true")
    args=p.parse_args()
    result=(exhaustive if args.job=="enumeration" else replication)(args.folder)
    output=BASE/(args.job+".json")
    if args.write:save(output,result)
    else:check(load(output)==result,"derived evidence changed")
    print("verified",args.job,len(result))
