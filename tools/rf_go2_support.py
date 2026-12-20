"""Post hoc support diagnosis on a fixed 36-command subset. Preserve the official E12 scorer."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
from unittest.mock import patch
import json
import sys
import numpy as np
import torch as t

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools import rf_world_state as st,rf_quality_behavior as beh
from tools.rf_world_paths import Plant
from tools.rf_world_state import load,save,check,digest

JOBS=[(f"c01-{arm}",s) for s in (941001,941003) for arm in ("N_guard","N_event","high","N_outcome")]+[
    (f"c02-{arm}",s) for s in (941010,941015) for arm in ("N_guard","N_event")]


def durations(bits):
    ends=np.diff(np.r_[False,bits,False].astype(int))
    lengths=np.where(ends==-1)[0]-np.where(ends==1)[0]
    return int(lengths.max(initial=0))


def case(root,w,s):
    from p04 import e12_score as scorer
    st.bind()
    path=root/"audit20/support"/f"{w}-{s}.json"
    if path.exists():
        old=load(path)
        check(old["source"]==digest(__file__),"code drift")
        return old
    base=root/"behave18"
    p=base/"run"/w/str(s)/"update-000512.pt"
    ck=load(base/"records"/(w+".json"))["learners"][str(s)]["checkpoints"]["512"]["checkpoint"]
    check(digest(p)==ck,"changed weights")
    cp=t.load(p,map_location="cpu",weights_only=True)
    actor=st.fx.nets()[0]
    actor.load_state_dict(cp["actor"])
    old=scorer.exchanges
    visits=[]
    def observe(fz,n=21):
        val=old(fz,n)
        row=dict(strict=int(val[0]),first=int(val[1]),short=int(old(fz,11)[0]),
                 long=int(old(fz,31)[0]),relax=int(old(fz*1.10,n)[0]),
                 pair=[],peak=fz.max(0).tolist(),loaded=(fz>=scorer.signal.TH).mean(0).tolist(),
                 low=(fz<1.).mean(0).tolist(),hash=__import__("hashlib").sha256(fz.tobytes()).hexdigest())
        for diag,legs in enumerate(scorer.signal.DIAG):
            opp=scorer.signal.DIAG[1-diag]
            on=(fz[:,legs]>=scorer.signal.TH).all(1)
            off=(fz[:,opp]<1.).all(1)
            row["pair"].append(dict(max_on=durations(on),max_off=durations(off),
                                     max_overlap=durations(on&off),union=int((on&off).sum())))
        visits.append(row)
        return val
    with patch.object(scorer,"exchanges",observe):
        result=beh.evaluate(actor.eval(),Plant())
    full=[i for i,bits in enumerate(result["flags"]) if bits[0]]
    check(len(full)==len(visits) and all(bool(r["strict"])==result["flags"][i][-1]
         for i,r in zip(full,visits)),"coverage")
    for i,r in zip(full,visits):r["case"]=result["ids"][result["stops"][i]]
    res=dict(wave=w,seed=s,checkpoint=ck,source=digest(__file__),evaluation=digest(beh.__file__),
             scores=result,visits=visits,summary={k:sum(v[k]>0 for v in visits) for k in ("strict","short","long","relax")})
    save(path,res)
    return res


if __name__=="__main__":
    root=Path(sys.argv[1]).resolve()
    folder=root/"audit20/support"
    folder.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=5) as pool:
        cases=[pool.submit(case,root,w,s) for w,s in JOBS]
        for f in as_completed(cases):
            v=f.result()
            print(v["wave"],v["seed"],v["scores"]["success"],v["scores"]["fall"],len(v["visits"]),v["summary"],flush=True)
    save(root/"audit20/support.json",dict(results=[f.result() for f in cases]))
