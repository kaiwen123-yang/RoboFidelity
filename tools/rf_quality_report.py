"""Integrity checks and held-out accounting for physical and learning-risk metrics."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import statistics as ss
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools.rf_quality_probe import tag,STEPS,ARMS,SEEDS
from tools.rf_world_state import check,digest,load,save,DEV,TEST,STARTS,key
from tools import rf_quality_targets as tg

BASE=ROOT/"data/quality"
FIXED=("random","event","td","physics","value","action","boundary","blend","guard")
QUOTA=(*FIXED,"reserve","matched")
METHODS=(*QUOTA,"low","high")
AXES=("N","L")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def bundle(folder,name):
    info=load(BASE/"bundles"/(name+".json"))
    path=folder/(name+".zip")
    check(info["name"]==path.name and digest(path)==info["sha256"] and
          path.stat().st_size==info["size"],"bundle digest "+name)
    z=zipfile.ZipFile(path)
    check(len(set(z.namelist()))==len(z.namelist())==info["files"] and
          sha(z.read("design.json"))==digest(BASE/"design.json"),"archive contents")
    return z


def counts(encoded):
    data=bytes.fromhex(encoded)
    check(len(data)==64,"mask length")
    return [int.from_bytes(data[j:j+2],"big").bit_count() for j in range(0,64,2)]


def decode(encoded):
    import numpy as np
    return np.unpackbits(np.frombuffer(bytes.fromhex(encoded),dtype=np.uint8)).reshape(32,16).astype(bool)


def check_profile(method,n):
    check(len(n)==32 and sum(n)=={"high":512,"low":0}.get(method,128),"quota")
    if method in FIXED:check(all(x==4 for x in n),"fixed count")
    if method in ("reserve","matched"):
        check(all(0<=x<=8 and abs(sum(n[:i+1])-4*(i+1))<=16 for i,x in enumerate(n)),"carry bound")


def ranks(values):
    import numpy as np
    order=np.argsort(values,kind="stable")
    left=np.flatnonzero(np.r_[True,np.diff(values[order])!=0])
    right=np.r_[left[1:],len(values)]
    rank=np.empty(len(values),dtype=float)
    rank[order]=np.repeat((left+right+1)/2,right-left)
    return rank


def roc(label,pred):
    import numpy as np
    n=int(label.sum());m=len(label)-n
    if n==0 or m==0:return None
    return float((ranks(pred)[label].sum()-n*(n+1)/2)/(n*m))


def contemporaneous(label,pred):
    """Condition on a decision instant. An easy or difficult entire policy cannot affect this score."""
    import numpy as np
    y=label.reshape(-1,16)
    x=pred.reshape(-1,16)
    n=y.sum(1)
    ids=np.flatnonzero((n>0)&(n<16))
    if len(ids)==0:return dict(ticks=0,auc=None)
    vals=x[ids]
    d=vals[:,:,None]-vals[:,None,:]
    correct=y[ids,:,None]&~y[ids,None,:]
    good=(((d>0)+.5*(d==0))*correct).sum((1,2))
    return dict(ticks=int(len(ids)),auc=float((good/(n[ids]*(16-n[ids]))).mean()))


def recover(x,d):
    import numpy as np
    z=np.clip((x-np.array(d["mu"]))/np.array(d["sd"]),-5,5).astype('f4')
    a,b,c,e,f,g=[np.array(w,dtype='f4') for w in d["weights"]]
    w=np.tanh(z@a+b)
    w=np.tanh(w@c+e)
    y=np.clip(w@f+g,0.,9.).reshape(4,len(x),2,-1)
    return y.mean(0)


def metrics(folder):
    import numpy as np
    results={}
    design=load(BASE/"design.json")
    check(all(digest(ROOT/k)==h for k,h in design["inputs"].items()),"frozen sources")
    with bundle(folder,"labels") as raw,bundle(folder,"measures") as z:
        model=json.loads(z.read("models/quality.json"))
        check(sha(z.read("models/quality.json"))==digest(BASE/"models/quality.json")
              and model["dev"]==list(DEV) and model["held"]==list(TEST)
              and model["source"]==digest(ROOT/"tools/rf_quality_rules.py"),"model")
        for label in ("rank","targets"):
            check(sha(z.read(label+".json"))==digest(BASE/(label+".json")) and
                  not load(BASE/(label+".json"))["failed"],"coverage")
        for axis in AXES:
            dev=[];ys=[];pred=[];rows=[];seed_id=[];stages=[]
            for s,u,p in tg.cases():
                name=key(s,u,p)
                receipt=z.read(f"targets/{name}.json")
                data=raw.read(f"targets/{name}.npz")
                rec=json.loads(receipt)
                check(sha(receipt)==load(BASE/"targets.json")["records"][name] and
                      sha(data)==rec["raw"] and rec["source"]==digest(tg.__file__) and
                      rec["orders"]==list(tg.ORDERS if s in DEV else tg.CHECKS),"signals")
                with np.load(io.BytesIO(data),allow_pickle=False) as y:
                    target=y[axis+"_y"]
                    if s in DEV:
                        dev.append(target.reshape(-1,2,len(tg.SIGNALS)))
                        continue
                    x=y[axis+"_x"].reshape(-1,42)
                value=recover(x,model["models"][axis])
                pred.append(value)
                ys.append(target.reshape(-1,2,len(tg.SIGNALS)))
                seed_id.extend([s]*len(x));stages.extend([u]*len(x))
                b=z.read(f"rank/{name}.json")
                r=json.loads(b)
                check(sha(b)==load(BASE/"rank.json")["records"][name] and r["input"]==sha(receipt) and
                      r["source"]==digest(ROOT/"tools/rf_quality_rank.py") and r["rules"]==model["source"] and
                      r["model"]==digest(BASE/"models/quality.json") and r["orders"]==list(tg.CHECKS),"rank")
                panels=[v for v in r["results"] if v["axis"]==axis]
                check([v["start"] for v in panels]==list(STARTS),"windows")
                for i,v in enumerate(panels):
                    check(v["cut"]==17 and set(v["metrics"])==set(METHODS),"causality")
                    rates={}
                    for k,item in v["metrics"].items():
                        n=counts(item["mask"]);check_profile(k,n)
                        rates[k]=n
                        bits=decode(item["mask"])
                        y=target[i*32:(i+1)*32]
                        total=np.where(bits[...,None],y[:,:,1],y[:,:,0]).sum((0,1))
                        check(np.allclose(total,item["sums"],atol=1.e-9,rtol=1.e-10),"allocation measure")
                        check(len(item["orders"])==4 and np.isfinite(item["orders"]).all(),"orders")
                    check(rates["reserve"]==rates["matched"],"dynamic placebo")
                    rows.append((s,u,v))
            y=np.concatenate(ys);x=np.concatenate(pred);dev=np.concatenate(dev)
            seed_id=np.array(seed_id);stages=np.array(stages)
            check(len(y)==61440 and len(dev)==81920 and len(rows)==120,"holdout size")
            measures={}
            for j,k in enumerate(model["heads"]):
                idx=tg.SIGNALS.index(k)
                low=y[:,0,idx];high=y[:,1,idx]
                value=x[:,0,j]
                threshold=float(np.quantile(dev[:,0,idx],.90))
                positive=low>threshold
                diff=x[:,0,j]-x[:,1,j]
                ids=np.argsort(-diff.reshape(-1,16),axis=1,kind="stable")[:,:4]
                chosen=np.zeros((len(y)//16,16),bool)
                np.put_along_axis(chosen,ids,True,axis=1)
                sel=chosen.flatten()
                risk_choice=np.zeros_like(chosen)
                by_risk=np.argsort(-value.reshape(-1,16),axis=1,kind="stable")[:,:4]
                np.put_along_axis(risk_choice,by_risk,True,axis=1)
                capacity=float(np.maximum(low-high,0.).sum())
                changes=low-high
                measures[k]=dict(threshold=threshold,n=int(positive.sum()),auc=roc(positive,value),
                    auc_by_seed={str(s):roc(positive[seed_id==s],value[seed_id==s]) for s in TEST},
                    auc_by_step={str(u):roc(positive[stages==u],value[stages==u]) for u in (128,320,448)},
                    precision_net_gain=float((positive&sel).sum()/sel.sum()),
                    recall_top_quarter=float((positive&sel).sum()/max(1,positive.sum())),
                    within_tick=contemporaneous(positive,value),
                    recall_risk_top_quarter=float((positive&risk_choice.flatten()).sum()/max(1,positive.sum())),
                    benefit_fraction=float(np.maximum(changes[sel],0.).sum()/max(capacity,1.e-14)),
                    low_mean=float(low.mean()),high_mean=float(high.mean()),
                    allocated_mean=float(np.where(sel,high,low).mean()),
                    low_improvement=float(changes[sel].sum()/max(low.sum(),1.e-14)))
            policy={}
            for m in METHODS:
                a=[v["metrics"][m] for s,u,v in rows]
                by_window=[ss.mean(z[0] for z in r["orders"]) for r in a]
                sums=np.array([r["sums"] for r in a]).sum(0)
                against={}
                for rival in ("random","event","td","physics","blend","matched"):
                    delta=[q-ss.mean(t[0] for t in v["metrics"][rival]["orders"]) for q,(_,_,v) in zip(by_window,rows)]
                    against[rival]=dict(won=sum(y<0 for y in delta),lost=sum(y>0 for y in delta),
                        by_seed={str(s):ss.mean(y for y,r in zip(delta,rows) if r[0]==s) for s in TEST})
                policy[m]=dict(D=ss.mean(by_window),kl=ss.mean(ss.mean(z[1] for z in r["orders"]) for r in a),
                   D_H=ss.mean(ss.mean(z[2] for z in r["orders"]) for r in a),
                   signals=dict(zip(tg.SIGNALS,(sums/len(y)).tolist())),against=against)
            budgets=Counter(n for _,_,v in rows for n in counts(v["metrics"]["reserve"]["mask"]))
            results[axis]=dict(holdout=len(y),windows=len(rows),metrics=measures,policies=policy,counts=budgets,
                               forced=sum(v["forced"] for _,_,v in rows))
    return dict(schema="rf.quality.measures.v1",axes=results)


def equal(a,b):
    if isinstance(a,dict):
        return isinstance(b,dict) and a.keys()==b.keys() and all(equal(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    if isinstance(a,float):
        return isinstance(b,(int,float)) and abs(a-b)<=1.e-8+1.e-6*abs(a)
    return a==b


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--write",action="store_true")
    a=p.parse_args()
    report=metrics(a.folder)
    dst=BASE/"measures.json"
    if a.write:save(dst,report)
    else:check(equal(json.loads(json.dumps(report)),load(dst)),"reconstruction")
    for axis,r in report['axes'].items():
        print(axis,r['counts'],r['forced'])
        for k,v in r['metrics'].items():
            print(k,v['n'],round(v['auc'],4) if v['auc'] else None,round(v['low_improvement'],4))
