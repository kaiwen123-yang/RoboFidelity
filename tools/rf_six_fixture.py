"""Synthetic scoring only: cross-check the gate-only scorer against frozen E12."""
import os
from pathlib import Path
import sys
import json
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"scripts"),str(ROOT)]
from tools import rf_six_evaluate as evaluator


def check_all(tmp):
    import numpy as np
    from p02x import gpu
    from p03 import cmd_eval
    from p04.e12_eval import schedule,verify_matrix
    ev=evaluator.ev
    base=ROOT/"assets/go2"
    ev.inputs(base)
    results={}
    with patch.object(cmd_eval,"PLAN",ROOT/"data/restart_cross"),ev.physics(gpu,base,"stock"),ev.model_paths(gpu,base):
        for name in evaluator.PANELS:
            m=schedule(name)
            row=gpu.inputs()[0]
            q=np.tile(row[:19],(384,1))
            v=np.tile(row[19:],(384,1))
            c,s=np.cos(m["yaw0"]/2),np.sin(m["yaw0"]/2)
            w,x,y,z=row[3:7]
            q[:,3:7]=np.stack([c*w-s*z,c*x-s*y,c*y+s*x,c*z+s*w],axis=1)
            q,v=q.astype("f4"),v.astype("f4")
            v[:,1]+=m["vy0"].astype("f4")
            m.update(q0=q,v0=v)
            assert verify_matrix(m,name)==evaluator.PANELS[name]
            heading=np.cumsum(.02*m["omega"],axis=0)
            factor=np.ones(384)
            factor[::4]=.4
            vel=np.zeros((600,384,18),"f4")
            vel[:,:,0]=np.cos(heading)*m["request"]*factor
            vel[:,:,1]=np.sin(heading)*m["request"]*factor
            vel[:,1::7,0]+=.1
            pose=np.tile(q,(600,1,1))
            pose[:,:,:2]+=.02*np.cumsum(vel[:,:,:2],axis=0)
            ctrl=pose[:,:,7:].copy()
            first=np.full(384,600)
            first[::3]=75
            first[::13]=495
            first[::17]=230
            reason=(first<600).astype("i4")
            reason[0]=2
            flags=np.zeros_like(vel[:,:,0],dtype="i4")
            flags[200,1]=1024
            m.update(first=first,reason=reason,vel=vel,pose=pose,ctrl=ctrl,warning=flags)
            fz=np.zeros((6000,384,4),"f4")
            fz.reshape(60,100,384,4)[:,:50,:,[0,3]]=30.
            fz.reshape(60,100,384,4)[:,50:,:,[1,2]]=30.
            fz[:,::5,:]=0.
            native=dict(qpos=np.repeat(pose,10,axis=0),qvel=np.repeat(vel,10,axis=0),
                        ctrl=np.repeat(ctrl,10,axis=0),warning=np.repeat(flags,10,axis=0),
                        fz=fz,torque=np.zeros((6000,384,12),"f4"),dt=.002,normalized_actor=ctrl*0)
            perf,signals=evaluator.compact(m,native)
            evaluator.full_check(m,native,signals,perf,tmp)
            assert 0<perf["strict"]<320
            results[name]=perf["strict"]
            del native
    print(json.dumps({"scope":"synthetic scorer equivalence only","matched_counts":results}))


if __name__=="__main__":
    assert os.getenv("CUDA_VISIBLE_DEVICES")=="-1" and __debug__
    check_all(os.getenv("TMPDIR"))
