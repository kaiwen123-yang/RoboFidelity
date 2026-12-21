"""Native split, two-rate CUDA graph submission and join for the pinned dense Go2."""
import ctypes as ct
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools import rf_impact_exec as last,rf_fuse_exec as io,rf_cost_exec as cost
from tools.rf_speed_trace import t,wp,check,Plant

P=ct.c_void_p
I=ct.c_int
MODES={"native_s":0,"native":1,"common":2,"wave":3,"double":3}


class Limits(ct.Structure):
    _fields_=[(k,P) for k in ("neutral","scale","lo","hi","jl","jh")]+[("trunk",I)]


class Out(ct.Structure):
    _fields_=[(k,P) for k in ("up","fall","bad","invalid","warning")]


class Shared:
    """Five extra 0.2 ms high steps and five heterogeneous steps in one graph.
    Both precision classes produce one common 2 ms endpoint before feedback.
    """
    def __init__(self,holder):
        p=holder.all
        self.slot=wp.zeros(1,dtype=int,device=p.data.qpos.device)
        self.xy=wp.from_torch(p.wp.xy,dtype=wp.float32)
        self.feet=wp.from_torch(p.wp.tr,dtype=wp.float32)
        tr,d=p.wp,p.data
        feedback,advance=last.kernels()
        head=holder.first
        with wp.ScopedCapture() as cap:
            for _ in range(5):head.mw.step(head.model,head.data)
            for _ in range(5):p.mw.step(p.model,p.data)
            tr.f.zero_()
            tr.support.contact_force(p.model,d,tr.ids,True,tr.six)
            wp.launch(tr.total,dim=d.naconmax,inputs=[d.contact.geom,d.contact.worldid,d.nacon,
                      tr.feet,tr.six,tr.f])
            wp.launch(feedback,dim=p.n,inputs=[d.qvel,tr.f,self.slot,self.xy,self.feet])
            wp.launch(advance,dim=1,inputs=[self.slot])
        self.graph=cap.graph


def executable(graph):
    # Warp 1.20 normally builds graph_exec lazily at first replay. Instantiate
    # only, so creation cannot advance a preserved trajectory or trace counter.
    from warp._src.context import runtime
    check(graph.graph_exec is None and graph.device.is_cuda,"graph lifecycle")
    handle=ct.c_void_p()
    ok=runtime.core.wp_cuda_graph_create_exec(graph.device.context,wp.get_stream().cuda_stream,
                                             graph.graph,ct.byref(handle))
    check(ok and handle.value,"graph instantiation")
    graph.graph_exec=handle
    return handle


def implementation(root,method,width=None):
    base=cost.implement(root,{0:"direct",4096:"direct"})
    class Native(base):
        def __init__(self,n,cfg,mode):
            super().__init__(n,cfg,mode)
            self.method=method
            self.known=width
            self.hint=None
            self.native={}
            self.counts={}
            self.reads=0
            self.limits_raw=[x.contiguous() for x in (self.neutral,self.scale,self.lo,self.hi,self.jlo,self.jhi)]
            self.limits=Limits(*io.addresses(self.limits_raw,[12]*6,self.q.device),self.body)
            self.run=self.io.lib.blend_submit
            self.run.restype=I
            self.run.argtypes=[ct.POINTER(io.Frame)]*3+[ct.POINTER(io.Action),ct.POINTER(Limits)]+[P]*5+[
                    ct.POINTER(Out)]+[P]*6+[I]*3
            self.begin=t.cuda.Event()
            self.join=t.cuda.Event()
            self.begin.record()
            self.join.record()

        def prepare_path(self,k,layout):
            check(layout in MODES and k%8==0 and 0<k<self.n,"layout")
            shared=layout=="common"
            count=2 if layout=="double" else 1
            key=k,shared,count
            if key not in self.native:
                self.prepare(k,"pack" if shared else "dual")
                parts,holder,_=self.plans[k,shared]
                jobs=[Shared(holder)] if shared else [last.Bundle(part[0],i==0,count)
                                                      for i,part in enumerate(parts)]
                for p,_,_,_,_ in parts:
                    check(p.warning.dtype==t.int32 and p.warning.is_contiguous() and p.body==self.body,
                          "solver outputs "+str(p.warning.dtype))
                handles=[executable(x.graph) for x in jobs]
                self.native[key]=(parts,jobs,handles)
            return self.native[key]

        def execute(self,actions,bias,down,selection):
            check(selection.dtype==t.bool and selection.shape==(self.n,) and selection.is_contiguous()
                  and selection.device==self.q.device and self.io.stream==t.cuda.current_stream(),"stream")
            k=self.known if self.hint is None else self.hint
            self.hint=None
            if k is None:
                k=int(selection.sum().item())
                self.reads+=1
            self.counts[k]=self.counts.get(k,0)+1
            if k in (0,self.n):
                t._assert_async((selection==(k==self.n)).all(),"direct")
                self.graph=self.high if k else self.low
                self.model.opt.timestep.fill_(.0002 if k else .0004)
                return Plant.step(self,actions,bias,down)
            parts,jobs,graphs=self.prepare_path(k,self.method)
            args=tuple(x.contiguous() for x in (actions,bias,down))
            check(all(len(v)==self.n and v.device==self.q.device for v in args),"input")
            src=io.action(args)
            values=tuple(t.empty(self.n,dtype=tp,device=self.q.device)
                         for tp in (t.float32,t.bool,t.bool,t.bool,t.int32))
            dst=Out(*(x.data_ptr() for x in values))
            # The side stream only uses storage owned by this instance or the
            # origin stream. The recorded join precedes return of every tensor.
            rc=self.run(ct.byref(self.io.base),ct.byref(parts[0][1]),ct.byref(parts[-1][1]),
                ct.byref(src),ct.byref(self.limits),selection.data_ptr(),self.io.order.data_ptr(),
                self.io.bad.data_ptr(),parts[0][0].warning.data_ptr(),parts[-1][0].warning.data_ptr(),
                ct.byref(dst),graphs[0],graphs[-1],self.io.stream.cuda_stream,self.side.cuda_stream,
                self.begin.cuda_event,self.join.cuda_event,k,5 if self.method=="double" else 10,MODES[self.method])
            check(not rc,"native graph submit "+str(rc))
            t._assert_async(self.io.bad[0]==0,"native count")
            self.wp.i+=10
            for part in parts:part[0].wp.i+=10
            return values

        def verify(self):
            wp.synchronize()
            check(all(b.slot.numpy()[0]==0 for _,jobs,_ in self.native.values() for b in jobs),"feedback")
    return Native
