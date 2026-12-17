"""Verify the seven intermediate E12 scores using only compact local records."""
from __future__ import annotations

from pathlib import Path
import math
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.rf_curve_score import NAMES,compare
from tools.rf_long_summary import verify_cases,check,load,digest
from tools import rf_curve_inputs as curve
from tools.rf_long_eval import MATRIX


DIR = ROOT/"data/rf_curve_score"
PRIOR = ROOT/"data/rf_curve15"


def check_row(row,reference,meta):
    verify_cases(row)
    require = check
    require(all(row[k]==meta[k] for k in ("name","train","seed","actor","checkpoint","update",
                                           "source","initial","schedule")),"actor identity")
    require(row["prior"]==compare(row,reference)==dict(first=0,reason=0,all384=True),
            "first failures or full counts changed")
    x = row["first_2s"]
    start = reference["cases"]["first"]
    require(len(x["path_m"])==len(x["displacement_m"])==len(start)==384,"movement count")
    dists,paths = [],[]
    for t,d,p in zip(start,x["displacement_m"],x["path_m"],strict=True):
        if t<100:
            require(d is None and p is None,"invalid early failure")
        else:
            require(d is not None and p is not None and math.isfinite(d) and math.isfinite(p)
                    and min(d,p)>=0 and d<=p+1.e-5,"invalid displacement")
            dists.append(d)
            paths.append(p)
    require(len(dists)==x["complete_2s"],"complete first two seconds")
    cases = row["cases"]
    post = [d for ok,d in zip(cases["full"],cases["post_position_m"],strict=True) if ok and d is not None]
    summary = dict(n_2s=len(dists),median_2s_m=median(dists) if dists else None,
                   median_path_m=median(paths) if paths else None,
                   median_post_m=median(post) if post else None,all384_fall=row["all384"]["fall"])
    summary.update({k:row["stops"][k] for k in ("n","full","before","dense_settled","speed","progress",
                    "position_ok","directed_dense_joint","post_switch_full","exchange_joint")})
    endpoint = ("full","before","dense_settled","speed","progress","position_ok")
    good = [all(cases[k][i] for k in endpoint) for i in range(320)]
    require(sum(good)==summary["directed_dense_joint"],"pre-exchange count")
    require(sum(bool(a and b>0) for a,b in zip(cases["full"],cases["post_switch_count"],strict=True))
            ==summary["post_switch_full"],"exchange among completed cases")
    return summary


def verify():
    inputs = load(curve.TABLE)
    curve.validate(inputs)
    models = {x["name"]:x for x in inputs["models"]}
    run = load(DIR/"summary.json")
    prior = load(PRIOR/"summary.json")
    receipts = {m["name"]:m["sha256"] for m in prior["models"]}
    check(run["schema"]=="rf.curve15.score.v1" and run["inputs"]==digest(curve.TABLE)
          and run["curve_sha256"]==digest(PRIOR/"summary.json") and
          run["script"]==digest(ROOT/"tools/rf_curve_score.py") and
          run["runner"]==digest(ROOT/"tools/rf_long_eval.py"),"protocol identity")
    check(run["worlds"]==7*384 and run["training_updates"]==0 and run["matrix"]==MATRIX
          and run["seed"]==8015 and run["arm"]=="coupled" and run["panel"]=="straight"
          and run["solver"]=="fixed" and all(run[k]==prior[k] for k in (
              "source","device","torch","numpy","mujoco","mjwarp","warp","matrix","solver")),
          "different evaluator")
    check(all(run["construction_calls"][k]>0 for k in ("order","cone","grad")),"missing hook")
    out = {}
    for i,(name,m) in enumerate(zip(NAMES,run["models"],strict=True)):
        f,old = DIR/(name+".json"),PRIOR/(name+".json")
        check(m["name"]==name and digest(f)==m["sha256"] and digest(old)==receipts[name],"checksum")
        row,reference = load(f),load(old)
        check(row["lane"]==i and all(row[k]==v for k,v in m.items() if k!="sha256"),"summary binding")
        check(m["actor"]==models[name]["actor"] and row["cases"]["stop"]==prior["stop"][64:]
              and row["cases"]["restart"]==prior["restart"][64:],"schedule or model mismatch")
        out[name] = check_row(row,reference,models[name])
    return out


if __name__=="__main__":
    for name,row in verify().items():
        print(name,row)
