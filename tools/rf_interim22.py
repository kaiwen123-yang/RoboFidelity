"""Offline slice of completed Go2 R2 and R3 records. No task, gate or score is written.
From the evidence root with repo on PYTHONPATH: python -B repo/tools/rf_interim22.py
"""
import hashlib
import json
from pathlib import Path
import numpy as np
from robofidelity import next22 as reg

P=Path("next22")
S=tuple(s for ids in reg.OLD.values() for s in ids)
N=5000


def read(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()


def matched(name,mask):
    return [int(a["mask"],16) for a in [row[name] for row in mask]]


def subgroup(cases):
    from robofidelity.strict import commands
    ids,data=commands(False)
    active=data["stop"]>=0
    assert len(ids)==36 and active.sum()==30
    result={}
    for mode,on in (("load",(data["down_N"]!=0).any(0)),("push",data["vy0"]!=0)):
        select=on[active]
        def array(k):
            return np.stack([np.unpackbits(np.frombuffer(bytes.fromhex(r[k]["mask"]),dtype=np.uint8))[:30] for r in cases])
        table={}
        for arm in ("e02","e04","e10","e20","d20"):
            ref,test=array("plain-"+arm),array(mode+"-"+arm)
            assert np.array_equal(ref[:,~select],test[:,~select])
            table[arm]=dict(plain=int(ref[:,select].sum()),perturbed=int(test[:,select].sum()),
                            differ=int((ref[:,select]!=test[:,select]).sum()))
        result[mode]=dict(exposed=int(select.sum())*len(cases),counts=table)
    return result


def pilots():
    result={}
    for k in ("state02","state10"):
        cohort={}
        for tag in ("first","again","partners","moved"):
            base=P/"probe"/k/tag
            r=read(base/"complete.json")
            assert r["run"]==sha(base/"run.json") and r["blocks"]==sha(base/"blocks.jsonl")
            assert r["updates"]==4 and not r["resumed"] and len(r["learners"])==4
            cohort[tag]=dict(receipt=sha(base/"complete.json"),loop_s=r["loop_s"],process_s=r["process_s"],
                         initial={s:v["init"] for s,v in r["learners"].items()})
        result[k]=cohort
    assert all(result["state02"][tag]["initial"]==result["state10"][tag]["initial"] for tag in cohort)
    return result


def stress():
    proof=read(P/"gates/r3.json")
    cases=[]
    for key,ids in reg.OLD.items():
        for s in ids:
            p=P/f"r3/{s}.json"
            z=read(p)
            assert sha(p)==proof["inputs"][str(s)] and z["seed"]==s and z["complete"] and z["update"]==512
            assert z["weights"]==sha(P/f"r2/ck/{key}/{s}/update-000512.pt")
            assert len(z["rows"])==25
            for r in z["rows"].values():
                assert r["worlds"]==36 and r["out_of"]==30 and r["strict"]==int(r["mask"],16).bit_count()
                assert r["joint_limit"]==0 and r["warnings"]==0 and r["fall"]==sum(x<600 for x in r["first"])
            cases.append(z["rows"])
    pick=np.random.default_rng(221222).integers(0,len(S),(N,len(S)))
    def row(c,k):
        ref=matched(c+"-e02",cases)
        obs=matched(c+"-"+k,cases)
        ys,fs=[[x[c+"-"+k][q]for x in cases]for q in ("strict","fall")]
        delta=np.asarray([y-x.bit_count()for x,y in zip(ref,ys)])
        lost=sum((x&~y).bit_count() for x,y in zip(ref,obs))
        gained=sum((y&~x).bit_count() for x,y in zip(ref,obs))
        if k!="e02":
            r=proof["rows"][c+"-"+k]
            assert r["differ"]==lost+gained and r["success"]==sum(ys) and r["falls"]==sum(fs)
        return dict(success=sum(ys),falls=sum(fs),lost=lost,gained=gained,
            change_pp=float(delta.mean()/30*100),ci_pp=np.quantile(delta[pick].mean(1)/30*100,[.025,.975]).tolist(),
            sign=[int((delta>0).sum()),int((delta==0).sum()),int((delta<0).sum())],by_seed=delta.tolist())
    data={c:{k:row(c,k) for k in ("e02","e04","e10","e20","d20")}for c in ("plain","load","slip","push","all")}
    combined={}
    for k in data["plain"]:
        cells=[d[k]for d in data.values()]
        r={j:sum(v[j]for v in cells)for j in ("success","falls","lost","gained")}
        delta=np.array([v['by_seed'] for v in cells]).sum(0)
        combined[k]=dict(r,change_pp=float(delta.mean()/150*100),ci_pp=np.quantile(delta[pick].mean(1)/150*100,[.025,.975]).tolist())
    return dict(rows=data,total=combined,exposed=subgroup(cases),gate=sha(P/"gates/r3.json"),counts=[480,576],unit="16 parents, fixed 30 scored and 36 fall cases per condition, five conditions")


def extract(s,u,plan):
    key=next(k for k,v in reg.OLD.items() if s in v)
    f=P/f"r2/match/{s}-{u}.npz"
    status=read(P/f"state/bias-{s}-{u}.json")
    assert status["state"]=="done" and status["code"]==0
    weight=f"r2/ck/{key}/{s}/update-{u:06d}.pt"
    with np.load(f,allow_pickle=False) as x:
        assert (int(x["seed"]),int(x["update"]),int(x["worlds"]))==(s,u,512)
        assert str(x["weights"])==plan["inputs"][weight]==sha(P/weight)
        assert str(x["program"])==plan["pins"]["tools/rf_cpu_lane.py"]
        info=json.loads(str(x["info"]))
        assert len(info)==108 and {(r["block"],r["name"]) for r in info}=={(b,k) for b in range(6) for k in ("H",*reg.PREDICT)}
        out={}
        for k in ("H",*reg.PREDICT):
            rows=[v for v in info if v["name"]==k]
            assert not any('invalid' in v for v in rows)
            v=np.stack([x[f"{k}-{i}"]for i in range(6)]).astype(np.float64)
            assert v.shape==(6,23948) and np.isfinite(v).all()
            if k=="H":h=v
            pair=lambda a,b:float((a.sum(0)@b.sum(0)-(a*b).sum())/30)
            hh,hl,ll=pair(h,h),pair(h,v),pair(v,v)
            vh,vl=float((h*h).sum()/6-hh),float((v*v).sum()/6-ll)
            diff=v-h
            out[k]=[hh,hl,ll,vh,vl,pair(diff,diff),float((diff*diff).sum()/6),
                 *[sum(r[t]for r in rows) for t in ("exchanges","falls","exchange_changed","reward","adv_change","seconds","kl")]]
    return dict(sha=sha(f),values=out)


def summarize(rows):
    seeds=sorted(rows)
    idx=np.random.default_rng(221222).integers(0,len(seeds),(N,len(seeds)))
    def calc(a):
        x,y,z,v,w,b,d=a.T[:7]
        with np.errstate(all="ignore"):
            result=np.stack([y/np.sqrt(x*z),np.sqrt(z/x),w/v,b/x,d/(x+v)],1)
        result[(x<=0)|(z<=0)|(v<=0)]=np.nan
        return result
    base=np.array([rows[s]["values"]["H"]for s in seeds])
    out={}
    for k,tag in reg.PREDICT.items():
        values=np.array([rows[s]["values"][k] for s in seeds])
        mean=values.mean(axis=0)
        bs=calc(values[idx].mean(1))
        ok=np.isfinite(bs).all(1)
        ci=np.quantile(bs[ok],[.025,.975],axis=0)
        point=calc(mean[None])[0]
        out[tag]=dict(point=point.tolist(),ci=ci.tolist(),resolved=float(ok.mean()),
              slice_only=reg.decision(ci,ok.mean()>.99),exchange_ratio=mean[7]/base[:,7].mean(),
              falls=int(values[:,8].sum()),event_flips=int(values[:,9].sum()),
              reward_delta=(mean[10]-base[:,10].mean())/6,relative_advantage=mean[11]/6,
              cpu_s=mean[12]/6,kl=mean[13]/6)
    return dict(seeds=seeds,cases=len(seeds)*6,reference_cpu_s=float(base[:,12].mean()/6),reference_falls=int(base[:,8].sum()),
         reference_events=int(base[:,7].sum()),signal=base[:,0].mean()/(base[:,0]+base[:,3]).mean(),methods=out)


def main():
    if not __debug__:raise RuntimeError("use checked Python")
    plan=read(P/"cpu.json")
    assert sha(P/"cpu.json")==read(P/"gates/registration.json")["evidence"]["cpu.json"]
    assert not (P/"device/verdict").exists() or not list((P/"device/verdict").glob("*.json"))
    late={s:extract(s,512,plan)for s in S}
    early={s:extract(s,64,plan)for s in S[:8]}
    evidence=dict(scope="Diagnostic only. This is not the registered five-age R2 prediction. First eight identities fixed across the paired early-late comparison.",
        plan=sha(P/"cpu.json"),samples=N,columns=["cosine","norm_ratio","variance_ratio","bias2_ratio","paired2_ratio"],
        r2=dict(late16=summarize(late),early8=summarize(early),late8=summarize({s:late[s]for s in early}),
             inputs={f"{s}-{u}":v["sha"] for u,data in ((64,early),(512,late)) for s,v in data.items()}),
        r3=stress(),pilot_only=pilots())
    print(json.dumps(evidence,sort_keys=True,allow_nan=False))


if __name__=="__main__":main()