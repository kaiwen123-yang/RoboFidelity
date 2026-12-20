"""Signed local benefit, event cancellation and pair interference on frozen Go2 branches."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import zipfile
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools.rf_world_state import load,check,digest
from tools.rf_behavior_campaign import ARMS
from tools.rf_behavior_snapshot import estimate
from tools.rf_behavior_probe_report import costs

RULES=("random","event","td","guard","outcome")
NAMES=("path","net","tail")
# Same 12 methods in each block. No access to the final high reference from block two.
SHARED=tuple(k for k in ARMS if k!="high")


def metrics(x,ref,unit):
    d=x.astype(float)-ref
    pos=np.maximum(d,0)
    e=np.stack([pos[...,0]+2.5*abs(d[...,8]),pos[...,1]+np.maximum(-d[...,7],0),pos[...,2],
               10*abs(d[...,3])+10*abs(d[...,9])+4*(pos[...,4]+pos[...,5]),abs(d[...,6])],axis=-1)
    path=e.mean(1)
    net=path.copy()
    net[:,4]=abs(d[...,6].mean(1))
    net[:,0]=pos[...,0].mean(1)+2.5*abs(d[...,8].mean(1))
    return np.stack([np.log1p(v/unit).clip(0,8).mean(1) for v in (path,net,e[:,8:].mean(1))],-1)


def read_panel(job):
    root,w,step=job
    archive=root/"bundles"/f"{w}-probe{step}.zip"
    check(digest(archive)==load(root/"checks"/f"{w}-probe{step}.json")["archive"],"probe hash")
    model=load(root/"models/local.json")
    data=[]
    with zipfile.ZipFile(archive) as z:
        for name in sorted(z.namelist()):
            if not name.endswith(".npz"):continue
            payload=z.read(name)
            meta=json.loads(z.read(name[:-3]+"json"))
            check(hashlib.sha256(payload).hexdigest()==meta["file"] and meta["wave"]==w and
                  meta["update"]==step and meta["horizon"]==16,"input binding")
            with np.load(io.BytesIO(payload),allow_pickle=False) as a:
                for ax,ref in (("L","Q"),("N","T")):
                    unit=np.array(model["models"][ax]["unit"][:5])
                    y=np.stack([metrics(a[k],a[ref],unit) for k in (ax,"H")],1)
                    masks={m:a[ax+"_"+m+"_mask"] for m in RULES}
                    old=costs(a[ax+"_magnitude"],unit,masks)
                    check(abs(y[:,0,0].mean()-old["all_low"])<1e-6 and
                          abs(y[:,1,0].mean()-old["all_high"])<1e-6,"original objective")
                    diff=(a[ax][:,:,6]-a[ref][:,:,6])
                    changed=np.abs(diff).sum(1)
                    counts=[int((changed>0).sum()),int(((changed>0)&(diff.sum(1)==0)).sum()),
                            int((np.abs(diff).sum())),int(abs(diff.sum(1)).sum())]
                    data.append((ax,w,step,meta["seed"],a["features"].astype(float),y,masks,counts))
    check(len(data)==16,"policies")
    return data


def top(x,k):
    idx=np.argsort(-x,axis=1,kind="stable")[:,:k]
    out=np.zeros_like(x,dtype=bool)
    np.put_along_axis(out,idx,True,axis=1)
    return out


def learn(train,test,used=None):
    # Fixed random nonlinear features and ridge regression of signed within-tick benefit.
    def matrices(rows):
        x=np.concatenate([a[4] for a in rows],0)
        y=np.concatenate([a[5][:,0,:]-a[5][:,1,:] for a in rows],0)
        return x if used is None else x[:,used],y
    x,y=matrices(train)
    z,_=matrices(test)
    check(np.isfinite(x).all() and np.isfinite(z).all(),"features")
    mean=x.mean(0);sd=x.std(0).clip(.001)
    rng=np.random.default_rng(61220)
    weights=rng.normal(size=(x.shape[1],128))/np.sqrt(x.shape[1])
    bias=rng.normal(size=128)*.5
    def design(inputs):
        q=((inputs-mean)/sd).clip(-5,5)
        f=np.column_stack([q,np.tanh(q@weights+bias)])
        return (f.reshape(-1,16,f.shape[1])-f.reshape(-1,16,f.shape[1]).mean(1,keepdims=True)).reshape(f.shape)
    xx=design(x)
    beta=np.linalg.solve(xx.T@xx+.002*len(x)*np.eye(xx.shape[1]),xx.T@y)
    return (design(z)@beta).reshape(len(test),20,16,3)


def evaluate(all_rows,axis,step):
    tr=[r for r in all_rows if r[0]==axis and r[1].startswith("c01-") and r[2]==step]
    te=[r for r in all_rows if r[0]==axis and r[1].startswith("c02-") and r[2]==step]
    check(len(tr)==len(te)==96 and not {r[3] for r in tr}&{r[3] for r in te},"disjoint")
    pred=learn(tr,te)
    phys=learn(tr,te,[9,11,12,13,16,17,18,19,26,27,28,29,30,31,32,33])
    # Group 8 consecutive policies from the same training arm. Replace only the neighbor.
    check(all(te[i][1]==te[i+7][1] for i in range(0,96,8)),"neighbor order")
    rows=[];changes=[0,0,0]
    for j,r in enumerate(te):
        _,w,u,s,x,y,masks,ct=r
        low=y[:,0,:].reshape(20,16,3)
        high=y[:,1,:].reshape(20,16,3)
        cand={**masks,**{k:top(pred[j,:,:,i],4) for i,k in enumerate(NAMES)},
              "physical":top(phys[j,:,:,0],4)}
        own=pred[j,:,:,0]
        partners=[pred[j//8*8+(j+i)%8,:,:,0] for i in (1,2)]
        pairs=[np.column_stack([own,p]) for p in partners]
        global_masks=[top(v,8)[:,:16] for v in pairs]
        private=[top(v[:,:16],4) for v in pairs]
        changes[0]+=int(np.any(global_masks[0]!=global_masks[1],1).sum())
        changes[1]+=int(np.any(private[0]!=private[1],1).sum())
        changes[2]+=int((global_masks[0].sum(1)!=4).sum())
        check(all((v.sum(1)==4).all() for v in cand.values()),"budget")
        loss={k:np.where(m[:,:,None],high,low).mean((0,1)).tolist() for k,m in cand.items()}
        loss["uniform"]=(.75*low+.25*high).mean((0,1)).tolist()
        loss["oracle"]=[float(np.where(top(low[:,:,i]-high[:,:,i],4),high[:,:,i],low[:,:,i]).mean()) for i in range(3)]
        rows.append(dict(wave=w,seed=s,cost=loss,events=ct))
    scores={}
    for i,name in enumerate(NAMES):
        base=np.mean([r["cost"]["uniform"][i] for r in rows])
        scores[name]={}
        for method in rows[0]["cost"]:
            avg=lambda k:np.mean([r["cost"][k][i] for r in rows])
            paired=[np.mean([r["cost"]["td"][i]-r["cost"][method][i] for r in rows if r["seed"]==seed])
                    for seed in sorted({a["seed"] for a in rows})]
            scores[name][method]=dict(reduction_pct=100*(1-avg(method)/base),vs_td_abs=estimate(paired))
    return dict(axis=axis,update=step,development_seeds=sorted({r[3] for r in tr}),
                held_out_seeds=sorted({r[3] for r in te}),windows=1920,positions=30720,
                partner_change_global=changes[0],partner_change_private=changes[1],global_quota_miss=changes[2],
                events=np.sum([r["events"] for r in rows],axis=0).tolist(),scores=scores,rows=rows)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("base",type=Path)
    cli.add_argument("out",type=Path)
    args=cli.parse_args()
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="-1" and os.getenv("CODEX_HOOK")=="0","CPU")
    jobs=[(args.base,f"c{b:02d}-{k}",u) for b in (1,2) for k in SHARED for u in (128,384)]
    with ProcessPoolExecutor(max_workers=5) as pool:
        rows=[x for panel in pool.map(read_panel,jobs) for x in panel]
    results=[evaluate(rows,ax,u) for ax in ("N","L") for u in (128,384)]
    for item in results:
        print(item["axis"],item["update"],item["events"],item["partner_change_global"],
              {k:round(v["reduction_pct"],3) for k,v in item["scores"]["path"].items()},flush=True)
    args.out.write_text(json.dumps(dict(source=digest(__file__),model=digest(args.base/"models/local.json"),
                                       results=results),sort_keys=True,allow_nan=False)+"\n")
