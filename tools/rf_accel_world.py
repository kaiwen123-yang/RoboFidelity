"""Go2 per-world 2:1 subcycling. Share the final five launches and read all feet together."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools import rf_behavior_gpu as device
from tools.rf_speed_trace import wp, mw, t, Plant, Trace, check

BASE = device.WorldPlant
STATE = (*device.CARRY,"ctrl","xfrc_applied","overflow")


class SharedStep(BASE):
    """One stable permutation per action. The high-only subgraph aliases the prefix."""
    def __init__(self,n,cfg,mode,quota=128):
        check(mode=="split" and n%512==0 and 0<quota<512,"layout")
        super().__init__(n,cfg,"H")
        self.mode = mode
        self.k = n//512*quota
        self.quota = quota
        self.all = p = Plant(n,cfg)
        self.first = h = Plant(self.k,cfg)
        self.dest = device.state(p)
        # Each precision retains a separate set of transient contact and solver buffers.
        # Only the fields carrying state across a substep (and the controls) alias.
        for key in STATE:
            source = getattr(p.data,key)
            sub = getattr(h.data,key)
            check(source.shape[0]==n and sub.shape[0]==self.k and
                  source.shape[1:]==sub.shape[1:] and source.dtype==sub.dtype, key)
            subset = source[:self.k]
            check(subset.ptr==source.ptr and subset.shape==sub.shape,"non-contiguous prefix")
            setattr(h.data,key,subset)
        p.model.opt.timestep = wp.full(n,.0004,dtype=wp.float32,device=p.data.qpos.device)
        wp.to_torch(p.model.opt.timestep)[:self.k].fill_(.0002)
        h.model.opt.timestep.fill_(.0002)
        p.wp = Trace(p)
        # One logical 2 ms interval. No feedback, change of action or reset at the midpoint.
        with wp.ScopedCapture() as cap:
            for _ in range(5):
                mw.step(h.model,h.data)
            for _ in range(5):
                mw.step(p.model,p.data)
        p.graph = cap.graph

    def execute(self,actions,bias,down,selection):
        check(selection.ndim==1 and selection.numel()==self.n and selection.dtype==t.bool,"mask")
        # Reject the wrong number of selected worlds even when the global count matches.
        t._assert_async((selection.reshape(-1,512).sum(1)==self.quota).all(),"private quota drift")
        ids = t.argsort(selection.int(),descending=True,stable=True)
        p = self.all
        device.copy_state(self.st,self.dest,ids)
        result = p.step(actions.index_select(0,ids),bias.index_select(0,ids),down.index_select(0,ids))
        for k,v in self.st.items():
            v.index_copy_(0,ids,self.dest[k])
        self.u.index_copy_(0,ids,p.u)
        self.wrench.index_copy_(0,ids,p.wrench)
        self.wp.tr.index_copy_(1,ids,p.wp.tr)
        self.wp.xy.index_copy_(1,ids,p.wp.xy)
        self.wp.i += 10
        return tuple(t.empty_like(v).index_copy_(0,ids,v) for v in result)
