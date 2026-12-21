"""Mixed Go2 without a per-feedback Python readout. The new graph owns a whole
2 ms feedback interval (or two), including contact forces and velocity traces.
Only disjoint simulations execute concurrently. No change to a private mask.
"""
from functools import lru_cache
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools import rf_cost_exec as engine,rf_fuse_exec as io
from tools.rf_speed_trace import t,wp,check,Plant

LAYOUTS=("oldserial","olddual","serial","burst","zip","double","reverse")


@lru_cache(None)
def kernels():
    @wp.kernel(module="unique",enable_backward=False)
    def feedback(v:wp.array2d[float],force:wp.array2d[float],slot:wp.array[int],
                 xy:wp.array3d[float],feet:wp.array3d[float]):
        w=wp.tid()
        j=slot[0]
        xy[j,w,0]=v[w,0]
        xy[j,w,1]=v[w,1]
        for k in range(4):
            feet[j,w,k]=force[w,k]
    @wp.kernel(module="unique",enable_backward=False)
    def advance(slot:wp.array[int]):
        slot[0]=(slot[0]+1)%10
    return feedback,advance


class Bundle:
    def __init__(self,p,high,count):
        self.sim=p
        self.count=count
        self.slot=wp.zeros(1,dtype=int,device=p.data.qpos.device)
        self.xy=wp.from_torch(p.wp.xy,dtype=wp.float32)
        self.feet=wp.from_torch(p.wp.tr,dtype=wp.float32)
        tr=p.wp
        d=p.data
        feedback,advance=kernels()
        check(count in (1,2) and tr.i%10==0 and p.wp.sim is p,"feedback origin")
        with wp.ScopedCapture() as cap:
            for _ in range(count):
                for _ in range(10 if high else 5):
                    p.mw.step(p.model,d)
                tr.f.zero_()
                tr.support.contact_force(p.model,d,tr.ids,True,tr.six)
                wp.launch(tr.total,dim=d.naconmax,inputs=[d.contact.geom,d.contact.worldid,d.nacon,
                          tr.feet,tr.six,tr.f])
                wp.launch(feedback,dim=p.n,inputs=[d.qvel,tr.f,self.slot,self.xy,self.feet])
                wp.launch(advance,dim=1,inputs=[self.slot])
        self.graph=cap.graph

    def begin(self,buffers):
        p=self.sim
        actions,bias,down=buffers
        x=p.neutral+p.scale*actions
        x[:,::3]+=bias[:,None]
        p.u.copy_(x.clamp(p.lo,p.hi))
        p.wrench[:,p.body,2]=-down
        p.warning.zero_()

    def finish(self):
        p=self.sim
        p.wp.i+=10
        upright=1.-2*(p.q[:,4].square()+p.q[:,5].square())
        fall=(p.q[:,2]<.12)|(upright<.36)
        limit=((p.q[:,7:]<p.jlo)|(p.q[:,7:]>p.jhi)).any(1)
        invalid=~t.isfinite(p.q).all(1)|~t.isfinite(p.v).all(1)
        return upright,fall,limit,invalid,p.warning.clone()


def implement(root,layout,window=1,known=False):
    check(layout in LAYOUTS and window in (1,2,4),"design")
    base=engine.implement(root,{k:("direct" if k in (0,4096) else "two" if layout=="oldserial"
                                  else "dual") for k in range(0,4097,128)})
    class Impact(base):
        def __init__(self,n,cfg,mode):
            super().__init__(n,cfg,mode)
            self.layout=layout
            self.cache={}
            self.external=None
            self.reads=0
            self.turn=0
            self.used=0
            self.route_log=[]

        def build(self,k,variant):
            if k in (0,self.n):return
            self.prepare(k,"dual")
            if variant.startswith("old"):return
            count=2 if variant=="double" else 1
            if (k,count) not in self.cache:
                parts=self.plans[k,False][0]
                self.cache[k,count]=[Bundle(part[0],i==0,count) for i,part in enumerate(parts)]

        def width(self,mask):
            if self.external is not None:
                # Read-only replay of masks whose count already resides on the host.
                k=self.external
                self.external=None
            elif known and self.turn%window==window-1:
                k=1024*window-self.used
            else:
                k=int(mask.sum().item())
                self.reads+=1
            self.turn+=1
            self.used=0 if self.turn%window==0 else self.used+k
            check(0<=k<=4096 and k%128==0,"quota aggregate")
            return k

        def execute(self,actions,bias,down,selection):
            variant=self.layout
            # Same state aliasing and IO for every new path. A fixed layout's
            # reference still performs its original D->H count synchronization.
            if variant.startswith("old"):
                check(self.external is None,"host bypass on reference")
                k=int(selection.sum().item())
                self.reads+=1
                self.build(k,variant)
            else:
                k=self.width(selection)
                self.build(k,variant)
            self.route_log.append(k)
            if k in (0,self.n):
                t._assert_async((selection==(k==self.n)).all(),"wrong endpoint")
                self.graph=self.high if k else self.low
                self.model.opt.timestep.fill_(.0002 if k else .0004)
                self.hist[k,"direct"]=self.hist.get((k,"direct"),0)+1
                return Plant.step(self,actions,bias,down)
            mode="two" if variant in ("serial","oldserial") else "dual"
            self.hist[k,mode]=self.hist.get((k,mode),0)+1
            parts=self.plans[k,False][0]
            self.io.rearrange(selection,k)
            args=tuple(x.contiguous() for x in (actions,bias,down))
            check(all(x.device==self.q.device and len(x)==self.n for x in args),"input")
            src=io.action(args)
            for part in parts:self.io.transfer(False,src,part)
            if variant.startswith("old"):
                def run(i):return parts[i][0].step(*parts[i][3])
                if mode=="two":outputs=[run(0),run(1)]
                else:
                    self.side.wait_stream(self.io.stream)
                    with t.cuda.stream(self.side),wp.ScopedStream(self.other,sync_enter=False,sync_exit=False):
                        low=run(1)
                    high=run(0)
                    self.io.stream.wait_stream(self.side)
                    for x in low:x.record_stream(self.io.stream)
                    outputs=[high,low]
            else:
                count=2 if variant=="double" else 1
                bundles=self.cache[k,count]
                for part,job in zip(parts,bundles,strict=True):job.begin(part[3])
                main=wp.get_stream()
                check(main.cuda_stream==self.io.stream.cuda_stream,"stream mismatch")
                if mode=="dual":self.side.wait_stream(self.io.stream)
                streams=(main,self.other if mode=="dual" else main)
                if variant in ("serial","burst"):
                    for i in (0,1):
                        for _ in range(10):wp.capture_launch(bundles[i].graph,stream=streams[i])
                else:
                    order=(1,0) if variant=="reverse" else (0,1)
                    for _ in range(10//count):
                        for i in order:wp.capture_launch(bundles[i].graph,stream=streams[i])
                if mode=="dual":self.io.stream.wait_stream(self.side)
                outputs=[job.finish() for job in bundles]
            out=[v.new_empty(self.n) for v in outputs[0]]
            for part,values in zip(parts,outputs,strict=True):
                self.io.transfer(True,src,part)
                ids=part[2].long()
                for dst,v in zip(out,values,strict=True):dst.index_copy_(0,ids,v)
            self.wp.i+=10
            return tuple(out)

        def verify_slots(self):
            check(all(int(b.slot.numpy()[0])==0 for group in self.cache.values() for b in group),"feedback slot")
    return Impact
