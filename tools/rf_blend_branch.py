"""Fresh parent-panel continuation. Four shuffles share everything before the first solve."""
import inspect
import os
from pathlib import Path
import sys
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools import rf_blend_parents as bank,rf_impact_branch as original
from tools.rf_world_state import load,check,digest
from robofidelity import order21 as plan
t=original.t
prior=original.prior


def initializer():
    code=inspect.getsource(prior.Branch.__init__)
    anchor='base=root.parent/"gain18"'
    check(code.count(anchor)==1,"parent path")
    ns=dict(vars(prior),PANEL=bank.PANEL,START=bank.START)
    import textwrap
    exec(compile(textwrap.dedent(code.replace(anchor,'base=root.parent/"blend21/parents"')),
                 "<blend21-parents>","exec"),ns)
    return ns["__init__"]


def inputs(x,net):
    order=t.argsort(net,descending=True,stable=True)
    rank=t.empty_like(net)
    rank[order]=t.arange(len(net),dtype=net.dtype)/max(1,len(net)-1)
    return t.stack((net,rank,x[:,0],x[:,1],x[:,3],x[:,10],1-x[:,17],x[:,18],x[:,21],x[:,26]),1)


def predict(x,model):
    assert tuple(model["seeds"])==plan.DEV and tuple(model["features"])==plan.FEATURES
    mu,sd,b,c=[t.as_tensor(model[k],device=x.device,dtype=x.dtype) for k in ("mu","sd","bias","matrix")]
    return b+((x-mu)/sd).clamp(-4,4)@c


class Fork(original.Fork):
    def __init__(self,root,spec):
        super().__init__(root,spec)
        self.fit=None
        self.accepted=0
        if spec["seed"] in plan.HOLD:
            self.fit=load(root/"results/order-model.json")
            check(self.s not in self.fit["seeds"],"seed leakage")

    def choose(self,j,cmd,obs,mu,raw,rnd,bank_,history,it):
        one=it==0 and j==0
        if self.arm not in ("tail","safe","stable32"):
            choice=super().choose(j,cmd,obs,mu,raw,rnd,bank_,history,it)
            if not one:return choice
        else:
            tag=self.arm
            self.arm="random"
            try:choice=super().choose(j,cmd,obs,mu,raw,rnd,bank_,history,it)
            finally:self.arm=tag
            if not one and tag!="stable32":return choice
        x=original.behavior.features(self.q,self.v,self.hist.hist.transpose(0,1),self.hist.last,
                self.shape.held,cmd,obs,raw,mu,self.nets[3].exp().expand_as(raw))
        z=inputs(x,original.score(x,self.heads))
        if one:self.first_input["x"]=z.tolist()
        if self.fit is None:return choice
        y=predict(z,self.fit)
        check(t.isfinite(y).all(),"tail scores")
        if one:self.first_input["predicted"]=y.tolist()
        if self.arm not in ("tail","safe","stable32"):return choice
        # Rank adverse success; forecast means and adverse fall risk are separate vetoes.
        score=y[:,1]
        allowed=(y[:,0]>0)&(y[:,1]>=0)&(y[:,2]<=0)&(y[:,3]<=0)
        if self.arm=="stable32":
            ranked=t.argsort(score.masked_fill(~allowed,-t.inf),descending=True,stable=True)
            valid=ranked[allowed[ranked]][:4]
            self.accepted+=len(valid)
            chosen=t.zeros_like(choice)
            chosen[valid]=True
            fill=t.argsort(rnd.masked_fill(chosen,-t.inf),descending=True,stable=True)
            chosen[fill[:4-len(valid)]]=True
            return chosen
        ids=t.argsort(rnd,descending=True,stable=True)
        chosen=t.zeros_like(choice)
        chosen[ids[:3]]=True
        if self.arm=="tail":allowed=t.ones_like(allowed)
        valid=allowed&~chosen
        if valid.any():
            self.accepted+=1
            chosen[score.masked_fill(~valid,-t.inf).argmax()]=True
            return chosen
        return choice


def run(root,name):
    bank.bind()
    cfg=plan.cases()[name]
    model=root/"results/order-model.json"
    source=original.save
    class Bound(Fork):
        def __init__(self,*args):
            super().__init__(*args)
            current.append(self)
    current=[]
    def write(path,data):
        check(len(current)==1 and data["spec"]==cfg,"branch")
        data.update(schema="rf.blend.branch.1",adapter=digest(__file__),accepted=current[0].accepted,
                    learned=digest(model) if cfg["seed"] in plan.HOLD else None)
        source(path,data)
    with patch.object(prior.Branch,"__init__",initializer()),patch.object(prior.st,"networks",bank.networks), \
         patch.object(original,"Fork",Bound),patch.object(original,"plan",plan),patch.object(original,"save",write):
        original.train(root,name)


if __name__=="__main__":
    check(os.getenv("CODEX_HOOK")=="0" and os.getenv("CUDA_VISIBLE_DEVICES")=="-1" and __debug__,"CPU")
    run(Path(sys.argv[1]),sys.argv[2])
