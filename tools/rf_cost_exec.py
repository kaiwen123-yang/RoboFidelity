"""Choose a captured path after (and only after) private action masks are sealed."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools import rf_fuse_exec as old
from tools.rf_speed_trace import t,wp,Plant,Trace,check
from tools.rf_accel_world import BASE,SharedStep,device

ROUTES=("two","dual","pack")


class Partition(old.Native):
    def __init__(self,root,p):
        super().__init__(root,p)
        self.variable=self.lib.partition_variable
        self.variable.argtypes=[old.P,old.P,old.P,old.I,old.I,old.P]
        self.variable.restype=old.I

    def rearrange(self,mask,k):
        check(mask.device==self.device and mask.shape==self.order.shape and mask.dtype==t.bool
              and mask.is_contiguous() and self.stream==t.cuda.current_stream(),"private mask")
        rc=self.variable(mask.data_ptr(),self.order.data_ptr(),self.bad.data_ptr(),
                         mask.numel(),k,self.stream.cuda_stream)
        check(rc==0,"partition launch")
        t._assert_async(self.bad[0]==0,"total changed")


def implement(root,routes,preload=()):
    class Routed(BASE):
        def __init__(self,n,cfg,mode):
            check(mode=="split" and n==4096,"8 private lanes")
            super().__init__(n,cfg,"H")
            self.cfg=cfg
            self.mode=mode
            self.io=Partition(root,self)
            self.high=self.graph
            device.coarse(self)
            self.low=self.graph
            self.side=t.cuda.Stream()
            self.other=wp.stream_from_torch(self.side)
            self.plans={}
            self.hist={}
            for k in preload:
                self.prepare(k,routes[k])

        def prepare(self,k,mode):
            if k in (0,self.n):
                check(mode=="direct","endpoint")
                return
            check(mode in ROUTES and k%8==0 and 0<k<self.n,"unsupported width")
            shared=mode=="pack"
            if (k,shared) in self.plans:return
            parts=[]
            if shared:
                holder=SharedStep(self.n,self.cfg,"split",k//8)
                pairs=[(holder.all,holder.dest)]
            else:
                holder=None
                pairs=[]
                for j,w in enumerate((k,self.n-k)):
                    p=Plant(w,self.cfg)
                    if j:device.coarse(p)
                    p.wp=Trace(p)
                    pairs.append((p,device.state(p)))
            start=0
            for p,state in pairs:
                buffers=tuple(t.empty(s,device=self.q.device) for s in ((p.n,12),p.n,p.n))
                ids=self.io.order[start:start+p.n]
                parts.append((p,old.frame(p,state),ids,buffers,old.action(buffers)))
                start+=p.n
            check(start==self.n,"incomplete assignment")
            # Keep model and aliased prefix storage alive until the graph is retired.
            self.plans[k,shared]=(parts,holder,pairs)

        def execute(self,actions,bias,down,selection):
            k=int(selection.sum().item())
            mode=routes[k]
            self.hist[(k,mode)]=self.hist.get((k,mode),0)+1
            if k in (0,self.n):
                check(mode=="direct","bad endpoint")
                self.graph=self.high if k else self.low
                self.model.opt.timestep.fill_(.0002 if k else .0004)
                return Plant.step(self,actions,bias,down)
            parts=self.plans[k,mode=="pack"][0]
            self.io.rearrange(selection,k)
            args=tuple(x.contiguous() for x in (actions,bias,down))
            check(all(x.device==self.q.device and len(x)==self.n for x in args),"actions")
            src=old.action(args)
            for part in parts:self.io.transfer(False,src,part)
            def run(i):
                return parts[i][0].step(*parts[i][3])
            if mode=="dual":
                self.side.wait_stream(self.io.stream)
                with t.cuda.stream(self.side),wp.ScopedStream(self.other,sync_enter=False,sync_exit=False):
                    low=run(1)
                high=run(0)
                self.io.stream.wait_stream(self.side)
                for a in low:a.record_stream(self.io.stream)
                outputs=[high,low]
            else:
                outputs=[run(i) for i in range(len(parts))]
            out=[v.new_empty(self.n) for v in outputs[0]]
            for part,values in zip(parts,outputs,strict=True):
                self.io.transfer(True,src,part)
                ids=part[2].long()
                for dst,v in zip(out,values,strict=True):dst.index_copy_(0,ids,v)
            self.wp.i+=10
            return tuple(out)
    return Routed
