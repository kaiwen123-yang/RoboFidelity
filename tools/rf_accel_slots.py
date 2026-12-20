"""Actual Go2 slot reuse, pause and rejoin, compared with isolated single-policy graphs.

This exercises the simulator boundary under an identical recorded control stream.
No claims about optimizer or policy resumption.
"""
import hashlib
import os
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools.rf_accel_probe import masks,observe,world
from tools.rf_speed_trace import init,fit,gpu,bank,cold,wp,t,check,save,digest

# Input order is the permanent policy ID, GPU position is assigned only after selection.
ROSTER=((0,1),(1,0),(0,2),(2,0,3,4),(0,),(4,0),(2,0,1,3),(1,0),(0,4,1,3),(0,2))


def stamp(data):
    values={}
    for key,x in data.items():
        a=x.cpu().contiguous().numpy()
        values[key]=hashlib.sha256(a.tobytes()).hexdigest()
    return values


def run(root,label,seed):
    base,cfg=init()
    file=root/"results"/(label+".json")
    check(not file.exists(),"duplicate")
    counts={s:sum(s in batch for batch in ROSTER) for s in range(5)}
    inputs={s:bank(512,seed+s,k) for s,k in counts.items()}
    choices={s:masks(512,seed+500+s,k) for s,k in counts.items()}
    def reset(s,k):
        return (t.arange(512,device="cuda")+s)%17==k if k in (2,5) else t.zeros(512,device="cuda",dtype=t.bool)
    reference={}
    log=[]
    with fit.physics(gpu,base,"fixed") as hooks,t.no_grad():
        sims={size:world.SharedStep(512*size,cfg,"split") for size in (1,2,4)}
        one=sims[1]
        for s,count in counts.items():
            x=inputs[s]
            cold(one,x)
            for j in range(count):
                one.reset(reset(s,j))
                result=one.execute(x[2][j],x[3],x[4],choices[s][j])
                reference[s,j]=stamp(observe(one,result))
            print("independent",s,count,flush=True)
        # Stage persistent state in private pinned memory on a copy stream. Only this
        # state crosses an action boundary; all controls are re-applied at the next action.
        stream=t.cuda.Stream()
        host,ready={},{}
        ticks={s:0 for s in counts}
        for s,x in inputs.items():
            cold(one,x)
            host[s]={k:t.empty_like(a,device="cpu",pin_memory=True) for k,a in one.st.items()}
            for k,a in host[s].items():
                a.copy_(one.st[k])
        wp.synchronize()
        for idx,roster in enumerate(ROSTER):
            p=sims[len(roster)]
            check(len(roster)==len(set(roster)),"duplicate admission")
            started=time.perf_counter()
            for i,s in enumerate(roster):
                if s in ready:
                    t.cuda.current_stream().wait_event(ready[s])
                for k,x in p.st.items():
                    x[i*512:(i+1)*512].copy_(host[s][k],non_blocking=True)
            p.reset(t.cat([reset(s,ticks[s]) for s in roster]))
            action=t.cat([inputs[s][2][ticks[s]] for s in roster])
            bias,down=(t.cat([inputs[s][j] for s in roster]) for j in (3,4))
            sel=t.cat([choices[s][ticks[s]] for s in roster])
            out=p.execute(action,bias,down,sel)
            stream.wait_stream(t.cuda.current_stream())
            with t.cuda.stream(stream):
                for i,s in enumerate(roster):
                    for k,x in p.st.items():
                        host[s][k].copy_(x[i*512:(i+1)*512],non_blocking=True)
                    ready[s]=stream.record_event()
            fields=observe(p,out)
            rows=[]
            for i,s in enumerate(roster):
                key=(s,ticks[s])
                actual=stamp({k:x[i*512:(i+1)*512] for k,x in fields.items()})
                delta=[k for k,h in actual.items() if reference[key][k]!=h]
                rows.append(dict(policy=s,action=ticks[s],slot=i,delta=delta,fields=actual,
                                 mask=stamp({"high":choices[s][ticks[s]]})["high"]))
                ticks[s]+=1
            # The physical frame will be reused, so finish its outgoing transfers first.
            stream.synchronize()
            log.append(dict(index=idx,roster=roster,rows=rows,including_audit_s=time.perf_counter()-started))
            print("live",idx,roster,[r["delta"] for r in rows],flush=True)
    exact=all(not row["delta"] for item in log for row in item["rows"]) and ticks==counts
    save(file,dict(schema="rf.accel.slots.1",exact=exact,seed=seed,ticks=ticks,frames=log,hooks=hooks,
                   source=digest(__file__),world=digest(world.__file__),reference={f"{s}-{j}":x
                   for (s,j),x in reference.items()},scope="simulator replay with fixed inputs; not PPO restart"))
    check(exact,"slot drift")


if __name__=="__main__":
    check(os.getenv("CODEX_HOOK")=="0" and __debug__,"scope")
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
