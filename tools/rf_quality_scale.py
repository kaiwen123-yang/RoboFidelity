"""Exploratory: lagged advantage scale, without using later states in the decision window."""
from pathlib import Path
import sys
import io
import json
import argparse
import math
import statistics as ss
import numpy as np
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools.rf_quality_report import BASE,check,save,load,digest,tag,SEEDS,STEPS,TEST,STARTS,sha,ranks
from robofidelity.stages import ORDER
from tools.rf_quality_probe import cases


def trace(raw):
    with np.load(io.BytesIO(raw),allow_pickle=False) as d:
        td=d["H_parts"].astype(float).sum(-1)-d["old"].astype(float)
        term=d["H_term"]
        values=[]
        for b in range(5):
            sl=slice(32*b,32*b+32)
            g=td[sl].copy()
            for j in range(30,-1,-1):
                g[j]+=.99*.95*g[j+1]*(~term[sl][j])
            values.append(float(g.std(ddof=1)))
    check(min(values)>0,"degenerate advantage variance")
    return values


def measure(raw,receipt,impact,levels):
    check(sha(raw)==receipt["file"],"panel")
    scale=trace(raw)
    windows=[]
    for b in range(1,5):
        row=impact["windows"][b]
        check(row["start"]==STARTS[b],"ordering")
        actual=row["measured"]
        x=row["pre"]
        lag=scale[b-1]
        val=levels["value"]*math.expm1(x["value"])
        td=levels["td"]*math.expm1(x["td"])
        windows.append(dict(start=row["start"],past=STARTS[b-1],sigma_lag=lag,inv_sigma=1./lag,
            sigma_now=scale[b],value=val,td=td,normalized_value=val/lag,normalized_td=td/lag,
            direct_adv=x["adv"],direct_clip=x["clip"],observed_td=actual["td"],
            measured_adv=actual["adv"],measured_clip=actual["clip"],measured_kl=actual["kl"],
            command_rad=actual["command_rad"]))
    return windows


def extract(root,from_raw):
    result={}
    def get(rel):
        if from_raw:return load(root/rel)
        return json.loads(packet.read(rel))
    if not from_raw:packet=zipfile.ZipFile(root/"follow.zip")
    design=get("design.json");model=get("models/quality.json")
    levels=dict(zip(model["heads"],model["models"]["L"]["level"]))
    for u in STEPS:
        for f in range(4):
            if not from_raw:src=zipfile.ZipFile(root/f"panel-{u}-{f}.zip")
            for group in cases(design):
                a,s,t=group[0]
                if t!=u or s not in SEEDS[2*f:2*f+2]:continue
                name=tag(a,s,u)
                path="raw/"+name+".npz"
                raw=(root/path).read_bytes() if from_raw else src.read(path)
                result[name]=measure(raw,get("receipts/"+name+".json"),get("impact/"+name+".json"),levels)
            if not from_raw:src.close()
    if not from_raw:packet.close()
    check(len(result)==368,"raw panels")
    return dict(source=digest(__file__),panels=result,scope="exploratory, first window excluded")


def corr(x,y):
    x=ranks(np.asarray(x));y=ranks(np.asarray(y))
    if not x.std() or not y.std():return None
    return float(np.corrcoef(x,y)[0,1])


def summarize(proof,panel):
    rows=[]
    for arm in ORDER:
        for s in TEST:
            for u in STEPS:
                name=panel["mapping"][tag(arm,s,u)]
                cells=proof["panels"][name]
                rows.append(dict(method=arm,seed=s,step=u,
                           **{k:ss.mean(w[k] for w in cells) for k in cells[0] if k not in ("past","start")}))
    measures=("sigma_lag","observed_td","measured_adv","measured_kl","command_rad","td","normalized_td")
    by_step={u:{k:ss.median(z[k] for z in rows if z["step"]==u) for k in measures} for u in STEPS}
    predictions={}
    for y in ("measured_adv","measured_clip","measured_kl","command_rad"):
        predictions[y]={}
        for x in ("value","td","direct_adv","direct_clip","inv_sigma","normalized_value","normalized_td"):
            def score(sample):return corr([z[x] for z in sample],[z[y] for z in sample])
            predictions[y][x]=dict(pooled=score(rows),per_step={u:score([r for r in rows if r["step"]==u])
                                                              for u in STEPS})
    return dict(n=len(rows),by_step=by_step,spearman=predictions)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    cli.add_argument("--source",action="store_true")
    cli.add_argument("--write",action="store_true")
    a=cli.parse_args()
    if a.source:save(a.folder/"scale.json",extract(a.folder,True))
    else:
        from tools.rf_quality_report import equal
        x=extract(a.folder,False)
        check(equal(x,load(BASE/"scale.json")),"raw evidence")
        d=summarize(x,load(BASE/"probe.json"))
        d=json.loads(json.dumps(d))
        if a.write:save(BASE/"scale-summary.json",d)
        else:check(equal(d,load(BASE/"scale-summary.json")),"summary")
        print(d["by_step"])
