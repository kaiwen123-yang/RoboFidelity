"""Matched numerical lane, true private quotas, new native execution only."""
from pathlib import Path
import os
import sys
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools import rf_impact_train as prior,rf_blend_exec as engine
from tools.rf_world_state import check,load,digest


def train(root,name,spec):
    mode=spec.get("executor","")
    if mode not in engine.MODES:
        return prior.train(root,name,spec)
    def implementation(workspace,layout,window,known):
        check(layout==mode and workspace==root,"layout")
        parent=engine.implementation(root,mode)
        class Native(parent):
            def __init__(self,*args):
                super().__init__(*args)
                self.cache=self.native
                self.route_log=[]
                self.remaining=window*1024

            def execute(self,actions,bias,down,selection):
                if known and (len(self.route_log)+1)%window==0:
                    k=self.remaining
                else:
                    k=int(selection.sum().item())
                    self.reads+=1
                self.route_log.append(k)
                self.remaining-=k
                if len(self.route_log)%window==0:
                    check(self.remaining==0,"private aggregate")
                    self.remaining=window*1024
                self.hint=k
                route="direct" if k in (0,self.n) else spec["route"]
                self.hist[k,route]=self.hist.get((k,route),0)+1
                return super().execute(actions,bias,down,selection)

            def verify_slots(self):
                self.verify()
        return Native
    pin=prior.old.base.signatures
    def provenance():
        return dict(pin(),submission=digest(__file__),native_driver=digest(engine.__file__),
                    native_cuda=digest(ROOT/"robofidelity/blend21.cu"))
    with patch.object(prior.engine,"implement",implementation),patch.object(prior.old.base,"signatures",provenance):
        prior.train(root,name,spec)


if __name__=="__main__":
    check(__debug__ and os.getenv("CODEX_HOOK")=="0" and not os.getenv("W61_SLOTS"),"isolated")
    root=Path(sys.argv[1])
    name=sys.argv[2]
    train(root,name,load(root/"specs"/(name+".json")))
