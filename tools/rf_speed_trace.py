"""Instrument a separate 4.0.0 Go2 CUDA graph. Never attaches to a training process."""
import argparse
from collections import Counter,defaultdict
from contextlib import ExitStack,contextmanager
import ctypes as ct
import importlib
import os
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
import torch as t
import warp as wp
import mujoco_warp as mw

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools.rf_world_state import check,digest,save,load
from robofidelity import rf_train as fit
from p02x import gpu
from p03.cmd_common import Plant
from p07.objectives import Trace

TAGS=("end","body","collision","assembly","smooth","init","gradient","hessian","cone",
      "cholesky","loop","line","constraint","finalize","integrate","idle","iteration")


class Markers:
    def __init__(self,directory):
        self.fn=ct.CDLL(str(directory/"lib/stamp.so")).stamp
        self.fn.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p]
        self.fn.restype=ct.c_int
        self.buffer=t.zeros((32000,3),device="cuda",dtype=t.int64)
        self.count=t.zeros(1,device="cuda",dtype=t.int32)
        self.stream=wp.get_stream()
        self.mark("idle")
        t.cuda.synchronize()
        self.count.zero_()
        self.active=False

    def mark(self,tag,ptr=None):
        code=self.fn(self.buffer.data_ptr(),self.count.data_ptr(),len(self.buffer),
                     TAGS.index(tag),ptr,self.stream.cuda_stream)
        check(code==0,f"marker error {tag} {code}")

    @contextmanager
    def instrument(self):
        f=importlib.import_module("mujoco_warp._src.forward")
        s=importlib.import_module("mujoco_warp._src.solver")
        c=importlib.import_module("mujoco_warp._src.constraint")
        start=mw.step
        def step(m,d):
            if not self.stream.is_capturing:return start(m,d)
            self.active=True
            self.mark("body")
            start(m,d)
            self.mark("end")
            self.active=False
        def pair(fn,pre,post):
            def run(*args,**kwargs):
                if self.active:
                    count=kwargs.get("nsolving",args[3] if len(args)>3 else None) if pre=="line" else None
                    self.mark(pre,count.ptr if count is not None else None)
                out=fn(*args,**kwargs)
                if self.active and post:self.mark(post)
                return out
            return run
        tiled=wp.launch_tiled
        def timed_tile(kernel,*a,**kw):
            if self.active and "_update_gradient_JTDAJ_dense_tiled" in kernel.key:
                self.mark("hessian")
            if self.active and "_update_gradient_cholesky" in kernel.key:
                self.mark("cholesky")
            if self.active and "_linesearch_iterative_kernel" in kernel.key:
                self.mark("iteration")
            return tiled(kernel,*a,**kw)
        launch=wp.launch
        def regular(kernel,*a,**kw):
            if self.active and "cone_by_world" in kernel.key:self.mark("cone")
            return launch(kernel,*a,**kw)
        with ExitStack() as stack:
            stack.enter_context(patch.object(mw,"step",step))
            for obj,name,pre,post in [
                (f.collision_driver,"collision","collision",None),
                (c,"make_constraint","assembly","smooth"),
                (s,"solve","init","integrate"),
                (s,"_solver_iteration","line","loop"),
                (s,"_update_constraint","constraint",None),
                (s,"_update_gradient","gradient","finalize")]:
                stack.enter_context(patch.object(obj,name,pair(getattr(obj,name),pre,post)))
            stack.enter_context(patch.object(wp,"launch_tiled",timed_tile))
            stack.enter_context(patch.object(wp,"launch",regular))
            yield

    def parse(self,n):
        count=int(self.count.item())
        check(0<count<len(self.buffer),"marker overflow")
        raw=self.buffer[:count].cpu().numpy()
        check((np.diff(raw[:,0])>=0).all(),"time reversed")
        result=[]
        for j,(ns,k,r) in enumerate(raw):
            key=TAGS[k]
            if key=="body":
                times=Counter();active=[];phases=[]
            if key=="end":
                check(active and active[0]==n and all(l>=v>0 for l,v in zip(active,active[1:])),"activation")
                result.append(dict(us=dict(times),active=active,intervals=phases))
                continue
            delta=(int(raw[j+1,0])-int(ns))*.001
            if key=="line":active.append(int(r))
            times[key]+=delta
            phases.append([int(k),round(delta,3)])
        check(len(result)==10,"step count")
        return result


def init():
    check(os.getenv("CODEX_HOOK")=="0" and mw.__version__=="4.0.0" and wp.__version__=="1.20.0","stack")
    t.set_num_threads(1)
    wp.config.quiet=True
    wp.config.kernel_cache_dir=os.environ["WARP_CACHE_PATH"]
    wp.init();wp.set_device("cuda:0")
    t.cuda.set_stream(wp.stream_to_torch(wp.get_stream()))
    check(t.cuda.current_stream().cuda_stream==wp.get_stream().cuda_stream,"stream")
    base=ROOT/"assets/go2"
    return base,fit.inputs(base)[0]


def bank(n,seed,count):
    rng=np.random.default_rng(seed)
    ids=rng.choice((319-count)*32,n,replace=n>(319-count)*32)
    i,j=ids//32,ids%32
    with np.load(ROOT/"assets/panels/sensitivity_sync.npz",allow_pickle=False) as z:
        vals=[z["Hq"][i,j],z["Hv"][i,j],np.tanh(z["raw"][i[None,:]+np.arange(1,count+1)[:,None],j[None,:]]),
              z["plan"][j,6],z["plan"][j,5]]
    return [t.as_tensor(x,dtype=t.float32,device="cuda") for x in vals]


def cold(sim,inputs):
    q,v,actions,bias,down=inputs
    mw.reset_data(sim.model,sim.data)
    sim.q.copy_(q);sim.v.copy_(v)
    sim.u.copy_(sim.neutral+sim.scale*actions[0])
    sim.u[:,::3]+=bias[:,None]
    sim.u.clamp_(sim.lo,sim.hi)
    sim.wrench[:,sim.body,2]=-down
    sim.warning.zero_()


def signature(sim):
    import hashlib
    return {k:hashlib.sha256(getattr(sim.data,k).numpy().tobytes()).hexdigest() for k in
            ("qpos","qvel","qacc_warmstart","qacc","time","solver_niter","nefc","qfrc_constraint","overflow")}


def trace(directory,n,repeats):
    base,cfg=init()
    timer=Markers(directory)
    data=[]
    with fit.physics(gpu,base,"fixed") as hooks:
        ref=Plant(n,cfg)
        with timer.instrument():prof=Plant(n,cfg)
        for i in range(repeats):
            inputs=bank(n,801100+i,4)
            for sim in (ref,prof):cold(sim,inputs)
            for j in range(4):
                timer.count.zero_()
                wp.capture_launch(ref.graph)
                wp.capture_launch(prof.graph)
                wp.synchronize()
                a,b=signature(ref),signature(prof)
                check(a==b,"instrumentation changed physics")
                values=timer.parse(n)
                it=wp.to_torch(prof.data.solver_niter).cpu().numpy()
                check(it.max()==len(values[-1]["active"]),"loop count")
                data.append(dict(panel=i,cell=j,steps=values,fields=a,mean_iterations=float(it.mean()),
                                 max_iterations=int(it.max()),warnings=int(prof.warning.ne(0).sum())))
            print(n,i,len(data),"verified",flush=True)
    steps=[s for a in data for s in a["steps"]]
    groups={k:[s["us"].get(k,0.) for s in steps] for k in TAGS if k not in ("end","idle")}
    check(all(sum(v)>0 for v in groups.values()),"incomplete profiler coverage")
    means={k:float(np.mean(v)) for k,v in groups.items()}
    medians={k:float(np.median(v)) for k,v in groups.items()}
    fraction=lambda d:sum(d[k] for k in (*TAGS[5:14],"iteration"))/sum(d.values())
    summary=dict(mean_us=means,median_us=medians,solve_mean_share=fraction(means),
                 solve_median_component_share=fraction(medians),steps=len(steps),
                 active_fraction=sum(sum(s["active"]) for s in steps)/(n*sum(len(s["active"]) for s in steps)),
                 mean_max_iterations=float(np.mean([len(s["active"]) for s in steps])),
                 mean_iterations=float(np.mean([sum(s["active"])/n for s in steps])),
                 warnings=sum(a["warnings"] for a in data))
    print(summary,flush=True)
    return dict(n=n,summary=summary,tags=TAGS,records=data,hooks=hooks,source=digest(__file__),
           cuda=digest(ROOT/"robofidelity/speed_stamp.cu"),panel=digest(ROOT/"assets/panels/sensitivity_sync.npz"),
           scope="shared GPU, conditional loop timestamps; includes markers and descheduling; fixed inputs")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("path",type=Path);p.add_argument("width",type=int)
    p.add_argument("--repeats",type=int,default=3)
    a=p.parse_args()
    dest=a.path/"results"/f"stages-{a.width}.json"
    check(not dest.exists(),"already measured")
    save(dest,trace(a.path,a.width,a.repeats))
