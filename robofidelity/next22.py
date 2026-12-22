"""Go2 development only. These constants do not change the frozen E12 rule."""
from collections import defaultdict

OLD={"f1-fine":range(968101,968109),"f2-fine":range(968109,968117)}
MATCH=(64,128,256,384,512)
POINTS=(64,128)
STEPS=128
CONTROLS=("n02","shuffle","soft10","c4","c6","c8","c10")
FAMILY={"e02":.2,"e04":.4,"e05":.5,"e10":1.,"e20":2.,"d20":2.}
ORDER=("e10","e02","e20","shuffle","n02","e04","e05","soft10","d20","c10","c8","c6","c4")
PREDICT={"L":"e04","M":"e05","S1":"e10","S2":"e20","D2":"d20","K20":"soft20",
         "N6":"n02","S1soft":"soft10","order":"shuffle","F":"finer","rounding":"rounding",
         "noise":"new_noise",**{f"I{i}":f"c{i}" for i in (4,6,8,10,12)}}
BANDS=dict(cosine=.90,norm_low=.8,norm_high=1.25,noise=1.25,bias2=.10)
LONG=False


def args(k):
    if k not in ORDER:raise ValueError(k)
    d=FAMILY.get(k,1. if k=="soft10" else .2 if k in ("shuffle","n02") else 2.)
    opts={"d20":["--integrator","discrete","--allow-slow"],"shuffle":["--reverse-order"],
          "n02":["--tolerance","1e-6"],"soft10":["--soft-ms","4"]}
    return ["--dt",str(d)]+( ["--iterations",k[1:]] if k.startswith("c") else opts.get(k,[]))


def decision(ci,valid):
    if not valid:return "unresolved"
    lo,hi=ci
    if (hi[0]<.9 or hi[1]<.8 or lo[1]>1.25 or lo[2]>1.25 or lo[3]>.10):return "adverse"
    if (lo[0]>=.9 and lo[1]>=.8 and hi[1]<=1.25 and hi[2]<=1.25 and hi[3]<=.10):return "supported"
    return "unresolved"


def cluster(rows):
    """Confidence intervals cluster the five dependent checkpoints of one training seed together."""
    import numpy as np
    by=defaultdict(dict)
    for r in rows:
        s,u=r["seed"],r["update"]
        if u in by[s] or r["blocks"]!=6:raise ValueError("duplicate or partial match")
        by[s][u]=[r[k]for k in ("hh","hl","ll","vh","vl","bias2","paired2")]
    seeds=sorted(s for s in by if sorted(by[s])==list(MATCH))
    report=dict(seeds=seeds,checkpoints=len(rows),classification="unresolved")
    if len(seeds)<2:return report
    values=np.array([[by[s][u] for u in MATCH]for s in seeds],float).mean(axis=1)
    def metrics(x):
        hh,hl,ll,vh,vl,b2,p2=x.T
        with np.errstate(divide="ignore",invalid="ignore"):
            y=np.stack((hl/np.sqrt(hh*ll),np.sqrt(ll/hh),vl/vh,b2/hh,p2/(hh+vh)),axis=-1)
        y[(hh<=0)|(ll<=0)|(vh<=0)]=np.nan
        return y
    center=metrics(values.mean(axis=0,keepdims=True))[0]
    sel=np.random.default_rng(221222).integers(0,len(values),(5000,len(values)))
    draws=metrics(values[sel].mean(axis=1))
    ok=np.isfinite(draws).all(1)
    report["resolved"]=float(ok.mean())
    if not np.isfinite(center).all() or not ok.any():return report
    ci=np.quantile(draws[ok],[.025,.975],axis=0)
    report.update(estimate=center.tolist(),ci95=ci.tolist(),
                  classification=decision(ci,ok.mean()>.99 and seeds==[s for ids in OLD.values() for s in ids]))
    return report


def summarize(match,invalid):
    out={}
    for key,arm in PREDICT.items():
        z=cluster(match.get(key,[]))
        z["invalid_blocks"]=invalid.get(key,0)
        if z["invalid_blocks"]:z["classification"]="unstable"
        out[arm]=z
    return out

def verify_bridge(old,actual):
    keys=("strict","all384","reason","mask","first","groups","hashes","exchange","actor","counts")
    def table(rows):
        r={(z["seed"],z["panel"]):z for z in rows}
        if len(r)!=24 or len(rows)!=24:raise ValueError("bridge coverage")
        return r
    a,b=table(old),table(actual)
    if a.keys()!=b.keys():raise ValueError("bridge identities")
    differences=[(s,p,k) for s,p in sorted(a) for k in keys if a[s,p][k]!=b[s,p][k]]
    if not all(len(v["hashes"])==7 for v in a.values()):raise ValueError("signals")
    return dict(checked=len(a),signals=168,first=differences[:1],differences=len(differences),passed=not differences)
