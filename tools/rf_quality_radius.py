"""Exploratory prior exposure: commanded-joint exploration radius and risk/noise ratios."""
from __future__ import annotations
import argparse
from pathlib import Path
import os
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools import rf_quality_probe as src,rf_world_state as st
from tools.rf_world_state import check,digest,load,save
from tools.rf_quality_scale import corr
from tools.rf_quality_report import BASE,STEPS,TEST,tag,STARTS,equal
from robofidelity.stages import ORDER
import statistics as ss


def radius(mu,std):
    scale=np.tile(np.array([.18,.32,.4]),4)
    return float(np.sqrt(np.mean((scale*(1.-np.tanh(mu.astype(float))**2)*std)**2)))


def produce(root):
    st.bind()
    started=time.time()
    values={}
    panel=load(root/"probe.json")
    model=load(root/"models/quality.json")
    level=dict(zip(model["heads"],model["models"]["L"]["level"]))
    for group in src.cases(src.manifest(root)):
        arm,s,u=group[0]
        name=tag(arm,s,u)
        path=root/"raw"/(name+".npz")
        rec=load(root/"receipts"/(name+".json"))
        check(panel["records"][name]==digest(root/"receipts"/(name+".json")) and digest(path)==rec["file"],"physics")
        cp=src.checkpoint(root,arm,s,u)
        check(digest(cp)==rec["checkpoint"]["checkpoint"],"weights")
        data=st.t.load(cp,weights_only=True,map_location="cpu")
        std=data["logstd"].double().exp().numpy()
        with np.load(path,allow_pickle=False) as a:
            mu=a["mu"]
            check(np.allclose(mu+std*a["noise"],a["raw"],atol=1.e-6),"actions")
        values[name]=dict(std=std.tolist(),command=[radius(mu[i:i+32],std) for i in range(0,len(mu),32)])
        if len(values)%64==0:print("read",len(values),flush=True)
    check(len(values)==368,"coverage")
    save(root/"radius.json",dict(schema="rf.quality.radius.v1",source=digest(__file__),
          input=digest(root/"probe.json"),seconds=time.time()-started,values=values))


def features():
    data=load(BASE/"radius.json")
    check(data["input"]==digest(BASE/"probe.json") and data["source"]==digest(__file__),"radius source")
    lag=load(BASE/"scale.json")["panels"]
    out={}
    for name,r in data["values"].items():
        z=lag[name]
        radius=np.array(r["command"][1:])
        check(len(radius)==4 and radius.min()>0,"nonpositive")
        out[name]=dict(radius=float(radius.mean()),inv_radius=float((1/radius).mean()),
                       td_ratio=float(np.mean([x["normalized_td"] for x in z]/radius)),
                       combined_scale=float(np.mean([x["inv_sigma"] for x in z]/radius)),
                       raw_sigma=ss.mean(r["std"]))
    return out


def summarize():
    f=features()
    panel=load(BASE/"probe.json")
    lag=load(BASE/"scale.json")["panels"]
    rows=[]
    for arm in ORDER:
        for seed in TEST:
            for u in STEPS:
                name=panel["mapping"][tag(arm,seed,u)]
                rows.append(dict(**f[name],step=u,**{k:ss.mean(v[k] for v in lag[name]) for k in
                           ("inv_sigma","normalized_td","command_rad","measured_kl","measured_adv")}))
    out=dict(stages={u:{k:ss.median(r[k] for r in rows if r["step"]==u) for k in f[name]} for u in STEPS})
    for y in ("command_rad","measured_adv","measured_kl"):
        def score(v):return corr([w[x] for w in v],[w[y] for w in v])
        out[y]={}
        for x in ("inv_sigma","normalized_td","inv_radius","td_ratio","combined_scale"):
            out[y][x]=dict(pooled=score(rows),by_step={u:score([r for r in rows if r["step"]==u]) for u in STEPS})
    return out


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--source",type=Path)
    a.add_argument("--write",action="store_true")
    p=a.parse_args()
    if p.source:produce(p.source)
    else:
        dst=BASE/"radius-summary.json"
        data=summarize()
        if p.write:save(dst,data)
        else:
            import json
            check(equal(json.loads(json.dumps(data)),load(dst)),"radius")
        print(data["stages"])
