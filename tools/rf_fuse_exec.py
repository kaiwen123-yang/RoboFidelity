"""Layout-only Go2 changes: stable CUDA partition, native packing, and independent streams."""
import ctypes as ct
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools import rf_accel_world as world
from tools.rf_speed_trace import t,wp,check

P=ct.c_void_p
I=ct.c_int


class Frame(ct.Structure):
    _fields_=[(k,P) for k in ("q","v","acc","warm","time","control","force","feet","xy")]+[("width",I),("wrench",I)]


class Action(ct.Structure):
    _fields_=[(k,P) for k in ("a","bias","down")]


def addresses(arrays,sizes,device):
    for a,n in zip(arrays,sizes,strict=True):
        check(a.numel()==n and a.device==device and a.is_contiguous() and a.dtype==t.float32,
              "unsupported field "+str((tuple(a.shape),a.dtype,a.stride(),n)))
    return [v.data_ptr() for v in arrays]


def frame(p,st):
    n=p.n
    check(p.q.is_cuda and p.wrench.shape[0]==n and p.wrench.shape[2]==6,"Go2 CUDA fields")
    a=[st[k] for k in ("qpos","qvel","qacc","qacc_warmstart","time")]+[p.u,p.wrench,p.wp.tr,p.wp.xy]
    return Frame(*addresses(a,[n*19,n*18,n*18,n*18,n,n*12,p.wrench.numel(),n*40,n*20],p.q.device),
                 n,p.wrench.numel()//n)


def action(x):
    n=x[0].shape[0]
    return Action(*addresses(x,[n*12,n,n],x[0].device))


class Native:
    def __init__(self,root,p):
        self.lib=ct.CDLL(str((root/"lib/pack.so").resolve(strict=True)))
        self.split=self.lib.partition_go2
        self.split.argtypes=[P,P,P,I,I,P]
        self.split.restype=I
        self.copy=self.lib.transfer_go2
        self.copy.argtypes=[I,ct.POINTER(Frame),ct.POINTER(Frame),ct.POINTER(Action),ct.POINTER(Action),P,P]
        self.copy.restype=I
        self.stream=t.cuda.current_stream()
        self.device=p.q.device
        self.lanes=p.n//512
        check(self.device.index==0 and p.n==self.lanes*512 and self.lanes in (1,2,4,8),"width")
        self.order=t.arange(p.n,device=self.device,dtype=t.int32)
        self.bad=t.empty(self.lanes,device=self.device,dtype=t.int32)
        self.base=frame(p,p.st)

    def partition(self,mask,shift):
        check(mask.device==self.device and mask.shape==self.order.shape and mask.dtype==t.bool
              and mask.is_contiguous() and self.stream==t.cuda.current_stream(),"mask/stream identity")
        code=self.split(mask.data_ptr(),self.order.data_ptr(),self.bad.data_ptr(),self.lanes,
                        shift,self.stream.cuda_stream)
        check(code==0,"partition launch "+str(code))
        t._assert_async(self.bad.sum()==0,"private mask quota")
        return self.order

    def transfer(self,back,src,part):
        p,view,ids,buffers,dest=part
        code=self.copy(int(back),ct.byref(self.base),ct.byref(view),ct.byref(src),ct.byref(dest),
                       ids.data_ptr(),self.stream.cuda_stream)
        check(code==0,"native transfer "+str(code))


def implementation(root,mode):
    if mode=="shared":
        return world.SharedStep
    if mode in ("serial","fine","low"):
        return world.BASE
    check(mode in ("pack","rotate","two","dual"),"unknown layout")
    separate=mode in ("two","dual")
    parent=world.BASE if separate else world.SharedStep

    class Layout(parent):
        def __init__(self,n,cfg,physical):
            check(physical=="split","mixed execution only")
            super().__init__(n,cfg,physical)
            self.io=Native(root,self)
            self.turn=0
            self.parts=[]
            start=0
            for p,st in (self.subsets if separate else [(self.all,self.dest)]):
                buffers=tuple(t.empty(size,device=self.q.device) for size in ((p.n,12),p.n,p.n))
                ids=self.io.order[start:start+p.n]
                self.parts.append((p,frame(p,st),ids,buffers,action(buffers)))
                start+=p.n
            check(start==n,"incomplete partition")
            if mode=="dual":
                self.stream=t.cuda.Stream()
                self.other=wp.stream_from_torch(self.stream)

        def execute(self,actions,bias,down,selection):
            shift=(self.turn*3+1)%self.io.lanes if mode=="rotate" else 0
            self.turn+=1
            self.io.partition(selection,shift)
            # Preserve ownership until the final scatter. Only the two disjoint physics
            # graphs and their feedback traces may run concurrently.
            args=(actions.contiguous(),bias.contiguous(),down.contiguous())
            check(all(x.device==self.q.device and len(x)==self.n for x in args),"input device/length")
            src=action(args)
            for part in self.parts:
                self.io.transfer(False,src,part)
            def run(j):
                p,_,_,buffers,_=self.parts[j]
                return p.step(*buffers)
            if mode=="dual":
                self.stream.wait_stream(self.io.stream)
                with t.cuda.stream(self.stream),wp.ScopedStream(self.other,sync_enter=False,sync_exit=False):
                    low=run(1)
                high=run(0)
                self.io.stream.wait_stream(self.stream)
                for a in low:
                    a.record_stream(self.io.stream)
                output=[high,low]
            else:
                output=[run(i) for i in range(len(self.parts))]
            out=[v.new_empty(self.n) for v in output[0]]
            for part,values in zip(self.parts,output,strict=True):
                self.io.transfer(True,src,part)
                ids=part[2].long()
                for dst,v in zip(out,values,strict=True):
                    dst.index_copy_(0,ids,v)
            self.wp.i+=10
            return tuple(out)
    return Layout
