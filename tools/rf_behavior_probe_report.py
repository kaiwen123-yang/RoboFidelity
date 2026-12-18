"""Recompute paired short-horizon costs and hindsight headroom from immutable probe bundles."""
from __future__ import annotations
import argparse
import hashlib
import io
import json
from pathlib import Path
import statistics
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools")]
from tools.rf_world_state import check,load,digest,save
from robofidelity.behavior import RULES,AXES


def costs(magnitude,unit,masks):
    import numpy as np
    check(magnitude.shape==(320,2,5) and np.isfinite(magnitude).all() and (magnitude>=0).all(),"response")
    loss=np.log1p(magnitude.astype("float64")/np.asarray(unit)).clip(0,8).mean(-1).reshape(20,16,2)
    low,high=loss[...,0],loss[...,1]
    # The offline upper bound on improvement gets to observe both potential outcomes.
    delta=low-high
    ids=np.argsort(-delta,axis=-1,kind="stable")[:,:4]
    best=np.zeros_like(low,dtype=bool)
    np.put_along_axis(best,ids,True,axis=1)
    check(set(masks)==set(RULES),"incomplete rule set")
    values={"all_low":float(low.mean()),"all_high":float(high.mean()),
            "uniform_expectation":float((.75*low+.25*high).mean())}
    for k,mask in {**masks,"hindsight":best}.items():
        check(mask.dtype==np.bool_ and mask.shape==(20,16) and (mask.sum(1)==4).all(),"4 of 16 per decision")
        values[k]=float(np.where(mask,high,low).mean())
    check(all(values["hindsight"]<=values[k]+1e-10 for k in (*RULES,"uniform_expectation")),"oracle")
    return values


def aggregate(rows):
    values={k:statistics.mean(v[k] for v in rows) for k in rows[0]}
    best=values["hindsight"]
    ref=values["uniform_expectation"]
    contrast={}
    for method in ("outcome","guard"):
        contrast[method]={}
        for base in ("random","event","td","uniform_expectation"):
            v=values[base]
            contrast[method][base]=dict(reduction_pct=100*(1-values[method]/v) if v else None,
                wins=sum(row[method]<row[base] for row in rows),ties=sum(row[method]==row[base] for row in rows))
    return dict(means=values,comparisons=contrast,headroom_pct=100*(1-best/ref) if ref else None,
                captured_pct={k:100*(ref-values[k])/(ref-best) if ref-best>1e-10 else None for k in RULES})


def summarize(base,archive,wave,step):
    import numpy as np
    plan=load(base/"design.json")
    local=base/"models/local.json"
    check(digest(local)==plan["local"] and wave in plan["waves"] and step in (128,384),"registration")
    units=load(local)["models"]
    prefix=f"shadow/{wave}-{step}/"
    lanes={}
    with zipfile.ZipFile(archive) as z:
        design=json.loads(z.read(prefix+"design.json"))
        check(design["wave"]==wave and design["method"]==plan["waves"][wave]["arm"],"arm")
        check(len(z.namelist())==len(set(z.namelist()))==25,"probe file count")
        for s in plan["waves"][wave]["seeds"]:
            tag=f"{s}-{step}-1"
            name=prefix+"evidence/"+tag
            meta=json.loads(z.read(name+".json"))
            payload=z.read(name+".npz")
            receipt=json.loads(z.read(prefix+"receipts/"+tag+".json"))
            ck=design["checkpoints"][str(s)][str(step)]["checkpoint"]
            check(meta["snapshot"]==ck==receipt["checkpoint"]["checkpoint"] and meta["seed"]==s
                  and meta["parent"]==receipt["file"] and meta["horizon"]==16 and not receipt["warnings"]
                  and meta["file"]==hashlib.sha256(payload).hexdigest() and meta["model"]==plan["local"],"probe identity")
            row={"checkpoint":ck}
            with np.load(io.BytesIO(payload),allow_pickle=False) as data:
                for axis in AXES:
                    v=costs(data[axis+"_magnitude"],units[axis]["unit"][:5],
                            {m:data[f"{axis}_{m}_mask"] for m in RULES})
                    check(all(abs(v[k]-meta["results"][axis]["comparison"][k])<1.e-6 for k in RULES),"cost drift")
                    row[axis]=v
            lanes[str(s)]=row
    return dict(schema="rf.behavior.probe.v1",wave=wave,step=step,source=digest(__file__),
                archive=digest(archive),design=digest(base/"design.json"),seeds=lanes,n_per_seed=320,
                horizon_s=.32,guard_scale=1,quota=[4,16],results={k:aggregate([v[k] for v in lanes.values()]) for k in AXES})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    p.add_argument("archive",type=Path)
    p.add_argument("wave")
    p.add_argument("step",type=int)
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    result=summarize(a.base,a.archive,a.wave,a.step)
    if a.out:
        if not a.out.exists():save(a.out,result)
        check(result==load(a.out),"inconsistent report")
    print(json.dumps(result["results"],indent=2))
