"""Single CPU process for one matched, later-start continuation of a completed parent."""
from pathlib import Path
import os
import sys
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools import rf_blend_branch as prev
from tools.rf_world_state import check,load,digest
from robofidelity import exchange22 as design

t=prev.t
old=prev.original


class Fork(prev.Fork):
    def __init__(self,root,spec):
        super().__init__(root.parent/"blend21",spec)
        self.strategy=spec["arm"]
        self.arm="stable32" if self.strategy=="absolute" else "random"
        self.stream.manual_seed(49022000+self.s)
        self.sampler.manual_seed(57022000+self.s)
        self.params=design.prepare(load(root/"model.json"),t,"cpu")
        self.moves=[]
        self.offered=0
        if self.strategy=="matched":
            name=design.group(self.s,spec["order"])+"-exchange.json"
            self.tape=load(root/"cpu"/name)["moves"]
            check(len(self.tape)==1024,"exchange schedule")

    def choose(self,j,cmd,obs,mu,raw,rnd,bank,history,it):
        m=super().choose(j,cmd,obs,mu,raw,rnd,bank,history,it)
        draw=t.argsort(rnd,stable=True,descending=True)
        if self.strategy=="matched":
            # This non-deployable sham copies only the yes/no intervention times.
            if self.tape[32*it+j]:
                m[draw[3]]=False
                m[draw[4]]=True
        elif self.strategy=="exchange" or (self.strategy=="pulse" and it<4):
            x=old.behavior.features(self.q,self.v,self.hist.hist.transpose(0,1),self.hist.last,
                      self.shape.held,cmd,obs,raw,mu,self.nets[3].exp().expand_as(raw))
            z=prev.inputs(x,old.score(x,self.heads))
            selected,eligible,_=design.replace_slot(z,draw,self.params)
            self.offered+=int(eligible.sum())
            m[draw[3]]=False
            m[selected]=True
        swaps=4-int(m[draw[:4]].sum())
        self.moves.append(swaps)
        return m


def run(root,name):
    prev.bank.bind()
    check(digest(root/"model.json")==load(root/"design.json")["model"],"model binding")
    objects=[]
    class Bound(Fork):
        def __init__(self,*args):
            super().__init__(*args)
            objects.append(self)
    write=old.save
    def record(path,data):
        obj,=objects
        check(len(obj.moves)==1024 and obj.s in design.HOLD,"coverage")
        data.update(schema="rf.exchange.branch.1",adapter=digest(__file__),moves=obj.moves,
                    offered=obj.offered,frozen=digest(root/"model.json"),
                    absolute=digest(root.parent/"blend21/results/order-model.json"))
        write(path,data)
    with patch.object(prev.bank,"START",design.START),patch.object(prev.prior.Branch,"__init__",prev.initializer()), \
         patch.object(prev.prior.st,"networks",prev.bank.networks),patch.object(old,"Fork",Bound), \
         patch.object(old,"plan",design),patch.object(old,"save",record):
        old.train(root,name)


if __name__=="__main__":
    check(__debug__ and os.getenv("CUDA_VISIBLE_DEVICES")=="-1" and os.getenv("CODEX_HOOK")=="0","CPU")
    run(Path(sys.argv[1]),sys.argv[2])
