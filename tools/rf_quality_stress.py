"""Post-hoc common TD perturbation. Hold value returns, physical trajectory and labels fixed."""
from __future__ import annotations
import argparse
import hashlib
import os
from pathlib import Path
import sys
import time
from types import FunctionType
import numpy as np
import torch as t

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools import rf_quality_probe as src,rf_quality_targets as targets,rf_world_state as st,rf_world_ppo as pr
from tools.rf_quality_report import check,save,load,digest,tag,STEPS,TEST,STARTS
from robofidelity.stages import ORDER

PERMS=(62411,62412)
ATTEMPTS=("td_only","fixed_noise","unit_ratio","lag_ratio")


def alternate(worker,baseline,adv):
    def fixed(z,unused):
        return baseline[0],adv,baseline[2],baseline[3]
    fn=FunctionType(pr.Replay.update.__code__,dict(vars(pr),advantages=fixed))
    return fn(worker,None)


def run(root):
    st.bind()
    t0=time.monotonic()
    table=load(root/"probe.json")
    clock=load(root/"scale.json")
    groups=sorted({table["mapping"][tag(k,s,u)] for k in ORDER for s in TEST for u in STEPS})
    result={}
    for name in groups:
        path=root/"raw"/(name+".npz")
        r=load(root/"receipts"/(name+".json"))
        check(digest(path)==r["file"],"physics")
        s,u=r["seed"],r["update"]
        nets,h=src.networks(root,r["arm"],s,u)
        check(h==r["weights"],"weights")
        with np.load(path,allow_pickle=False) as f:
            data={k:t.from_numpy(f[k]) for k in ("obs","raw","mu","old","H_parts","H_label","H_term",
                                                  "L_parts","L_label","L_term")}
        rows=[]
        for j in range(1,5):
            z=pr.block(data,j)
            v=pr.variant(z,"H")
            normal=pr.advantages(z,v)
            done=v[2]
            td=v[0].double().sum(-1)-z["old"].double()
            raw=targets.gae(td,done)
            sd=raw.std()
            lag=clock["panels"][name][j-1]["sigma_lag"]
            check(abs(float(sd)-clock["panels"][name][j-1]["sigma_now"])<1.e-10,"spread")
            # Common signed perturbation across seeds and phases. No access to the next window.
            gen=t.Generator().manual_seed(20680+j)
            noise=(2*t.randint(2,(32,16),generator=gen)-1).double()*.01
            disturbance=targets.gae(noise,done)
            advs=dict(td_only=pr.advantages(z,pr.variant(z,"L"))[1])
            for k,factor in (("fixed_noise",1.),("unit_ratio",float(sd)),("lag_ratio",lag)):
                # Compute the change in double precision; keep the original float32 point at zero.
                base=targets.standard(raw.flatten())
                new=targets.standard((raw+factor*disturbance).flatten())
                advs[k]=normal[1]+(new-base).float()
            out=dict(start=STARTS[j],sd=float(sd),lag=lag,
                     input_l2={k:float((v-normal[1]).norm()) for k,v in advs.items()},orders=[])
            for perm in PERMS:
                engine=pr.Replay(nets,z,pr.block(data,(j+1)%5),u,STARTS[j],perm)
                anchor=engine.update(v)
                values={}
                for k,adv in advs.items():
                    alt=alternate(engine,normal,adv)
                    d=pr.distance(alt,anchor)
                    d["command_rad"]=float(((alt[1].tanh()-anchor[1].tanh())*engine.scale).square().mean().sqrt())
                    values[k]=d
                check(all(t.equal(a,b) for a,b in zip(anchor,alternate(engine,normal,normal[1]))),"null intervention")
                out["orders"].append(values)
            rows.append(out)
        result[name]=rows
        print(name,len(result),round(time.monotonic()-t0,1),flush=True)
    save(root/"stress.json",dict(schema="rf.quality.stress.v1",source=digest(__file__),
              input=digest(root/"scale.json"),orders=PERMS,panels=result,seconds=time.monotonic()-t0))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    a=p.parse_args()
    run(a.root)
