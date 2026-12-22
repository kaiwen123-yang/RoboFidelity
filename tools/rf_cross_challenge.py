"""Separate development cohort after the original floor/ceiling results. Preserve the original 32."""
from pathlib import Path
from unittest.mock import patch
import os
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools import rf_cross_train as base
from tools.rf_pool import check,read,write,sha

SEEDS=tuple(range(1873201,1873205))
ASSESS=1889011


def plan(root):
    data=base.plan(root)
    data["pins"]["tools/rf_cross_challenge.py"]=sha(Path(__file__))
    data["scope"]="Separate task calibration, 20 ms residual feedback for G1. Wider box offsets for Panda. No comparison across versions."
    data["scenarios"]=dict(training="independent counter-based draws",evaluation=ASSESS,
        g1="unchanged motors, joint PD target feedback 2.5, residual at 0.22 scale",
        panda="pickup XY half-range 0.024 m",criteria="unchanged per robot")
    for job in data["tasks"]:
        job["run"][3]="{repo}/tools/rf_cross_challenge.py"
    return data


def train(root,key):
    from robofidelity import cross22 as lib
    class Calibrated(lib.Task):
        def __init__(self,*args):
            super().__init__(*args)
            if self.robot=="g1":
                self.scale*=.22
                self.k=lib.t.as_tensor(self.m.actuator_gainprm[:12,0].copy(),
                    dtype=lib.t.float32,device=self.device)
        def starts(self,mask):
            q,v=super().starts(mask)
            if self.robot=="panda":q[:,9:11]=self.home[9:11]+2*(q[:,9:11]-self.home[9:11])
            return q,v
        def control(self,a):
            target,push=super().control(a)
            if self.robot=="g1":
                q,v=self.plant.q[self.sl],self.plant.v[self.sl]
                correction=(187.5/self.k-1)*(self.u0[:12]-q[:,7:19])-(3/self.k)*v[:,6:18]
                target[:,:12]+=correction.clamp(-.35,.35)
            return target.clamp(self.lo,self.hi),push
    with patch.object(lib,"Task",Calibrated),patch.object(base,"plan",lambda path:read_checked(path)):
        base.train(root,key)


def read_checked(root):
    with patch.object(base,"plan",_original):
        return plan(root)


_original=base.plan
if __name__=="__main__":
    check(__debug__ and os.getenv("CODEX_HOOK")=="0" and os.getenv("CUDA_VISIBLE_DEVICES")=="-1","CPU only")
    mode,folder,*args=sys.argv[1:]
    root=Path(folder).resolve()
    with patch.object(base,"SEEDS",SEEDS),patch.object(base,"ASSESS",ASSESS):
        if mode=="build":
            x=plan(root)
            if (root/"cpu.json").exists():check(read(root/"cpu.json")==x,"design changed")
            else:write(root/"cpu.json",x)
            print(len(x["tasks"]),sha(root/"cpu.json"))
        elif mode=="train":train(root,*args)
        else:raise ValueError(mode)
