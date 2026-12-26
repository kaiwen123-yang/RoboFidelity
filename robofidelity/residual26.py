"""Instrument the frozen contact algorithms without changing their checked deployments."""
from __future__ import annotations
from pathlib import Path
import ctypes as ct
import hashlib

from robofidelity.checked26 import Solver
from tools.rf_pool import check

SOURCE=Path(__file__).resolve().parent
CASES={
    # cap, solver tolerance, low-request tolerance, scaled gap threshold
    # threshold -1: conservative arrival at limit; 0: only explicit convergence.
    "strict":(30,1e-8,1e-8,-1.),
    "stop":(30,1e-8,1e-8,0.),
    "extra":(60,1e-8,1e-8,0.),
    "bound8":(30,1e-8,1e-8,1e-8),
    "bound7":(30,1e-8,1e-8,1e-7),
    "change7":(30,1e-7,1e-7,0.),
    "low7":(30,1e-8,1e-7,0.),
    "change6":(30,1e-6,1e-6,0.),
}


def replace(text,old,new,num=1):
    check(text.count(old)==num,"source mismatch "+old[:70])
    return text.replace(old,new)


GAP=r"""
// An indicator in finite precision, not a verified bound on model error.
template <class R> __device__ __noinline__ R apparent_gap(const Arrow<R>& M,const R* g,R scale) {
    R x[NV];
    if (!solve(M,g,x)) return R(-1);
    double e=0.;
    for (int j=0;j<NV;++j) e+=double(g[j])*double(x[j]);
    return (e>=0 && isfinite(e)) ? R(.5*double(scale)*e) : R(-1);
}
"""


def generate():
    files={k:(SOURCE/k).read_text() for k in (
        "go2_fast.h","go2_fast_fill.h","go2_fast.cu","warp23.cu","guard26.cu")}
    z=files["go2_fast.h"]
    z=replace(z,"R clearance; };","R clearance; R cap_gap; int failure; };")
    z=replace(z,"template <class R> RF_HD void step(",GAP+"\ntemplate <class R> RF_HD void step(")
    # A failed pivot must never silently return an apparently finite accepted step.
    z=replace(z,"R smooth[NV]; solve(M, force, smooth);",
              "out.failure=0; out.cap_gap=0; R smooth[NV]; if(!solve(M,force,smooth)){out.failure=1;return;}")
    z=replace(z,"if (it >= o.iterations || scale*sqrt(gg) < o.tolerance || !solve(H, grad, dir)) break;",
              """if (!isfinite(gg)){out.failure=1;return;}
    if(scale*sqrt(gg)<o.tolerance) break;
    if(it>=o.iterations){out.cap_gap=apparent_gap(M,grad,scale);
      if(!(out.cap_gap>=0) || !isfinite(out.cap_gap))out.failure=1;
      break;}
    if(!solve(H,grad,dir)){out.failure=1;return;}""")
    z=replace(z,"  solve(E, force, acc);","  if(!solve(E,force,acc)){out.failure=1;return;}")
    # The shared header is instantiated from a host/device template.
    z=replace(z,"template <class R> __device__ __noinline__ R apparent_gap",
              "template <class R> __host__ __device__ __noinline__ R apparent_gap")
    files["go2_fast.h"]=z
    job=files["go2_fast.cu"]
    files["go2_fast.cu"]=replace(job,"float* clear; int* newton;",
           "float *clear; int* newton; float low_tol,accept; float* peak; int* reached;")
    w=files["warp23.cu"]
    w=replace(w,"int stop,steps;","int stop,steps; float cap_gap;")
    w=replace(w,"    w.stop=0;","    w.stop=0;w.cap_gap=0;")
    w=replace(w,"w.stop=it>=o.iterations || scale*sqrt(gg)<o.tolerance;",
       """w.stop=it>=o.iterations || scale*sqrt(gg)<o.tolerance;
      if(!isfinite(gg)){w.stop=1;w.cap_gap=-1;}
      else if(it>=o.iterations && !(scale*sqrt(gg)<o.tolerance))
          w.cap_gap=go2::apparent_gap(M,grad,scale);""")
    files["warp23.cu"]=w
    g=files["guard26.cu"]
    g=replace(g,"const go2::Options<float> opt{0.002f/sub,j.tolerance,j.limit};",
        """const go2::Options<float> opt{0.002f/sub,sub==10?j.tolerance:j.low_tol,j.limit};
    int reached=0; float peak=0;""",2)
    g=replace(g,"if(out.iterations>=j.limit)fail|=4;",
        """if(out.failure){j.newton[i]=-2;flags[i]=2;return;}
            if(out.iterations>=j.limit){
                ++reached; peak=fmaxf(peak,out.cap_gap);
                if(out.cap_gap>j.accept)fail|=4;
            }""")
    g=replace(g,"if(w.steps-before>=j.limit)fail|=4;",
        """if(!(w.cap_gap>=0) || !isfinite(w.cap_gap)){if(!lane){j.newton[i]=-2;flags[i]=2;}return;}
            if(w.steps-before>=j.limit){
                ++reached; peak=fmaxf(peak,w.cap_gap);
                if(w.cap_gap>j.accept)fail|=4;
            }""")
    g=replace(g,"    j.clear[i]=low;","    j.peak[i]=peak;j.reached[i]=reached;\n    j.clear[i]=low;")
    g=replace(g,"if(!lane){j.clear[i]=w.clearance;",
              "if(!lane){j.peak[i]=peak;j.reached[i]=reached;j.clear[i]=w.clearance;")
    g=replace(g,"int rf_checked26(","int rf_residual26(")
    g=replace(g,"int* flags,void* stream) {",
              "int* flags,int cap,float high,float low,float accept,float* peak,int* reached,void* stream) {")
    g=replace(g,"Job j{n,30,1e-8f,1e-3f,sub,q,v,warm,ctrl,down,xy,pos,load,nullptr,nullptr,clear,it};",
              "Job j{n,cap,high,1e-3f,sub,q,v,warm,ctrl,down,xy,pos,load,nullptr,nullptr,clear,it,low,accept,peak,reached};")
    files["guard26.cu"]=g
    return files


class Extended(Solver):
    def __init__(self,lib,source,n,setting):
        import torch as t
        super().__init__(lib,source,n)
        self.setting=setting
        self.peak=t.zeros_like(self.clear)
        self.reached=t.zeros_like(self.it)
        self.log=[]
        cap,hi,lo,tol=CASES[setting]
        def call(*args):
            return self.lib.rf_residual26(*args[:-1],cap,ct.c_float(hi),ct.c_float(lo),ct.c_float(tol),
                      ct.c_void_p(self.peak.data_ptr()),ct.c_void_p(self.reached.data_ptr()),args[-1])
        self.lib.rf_checked26=call

    def run(self,mode,sub,x,feedback):
        self.peak.zero_()
        self.reached.zero_()
        flags=super().run(mode,sub,x,feedback)
        self.log.append((self.peak.clone(),self.reached.clone()))
        return flags

    def summary(self):
        import torch as t
        loss,hits=[t.stack(x) for x in zip(*self.log,strict=True)]
        self.log=[]
        positive=loss[loss>0]
        q=(t.quantile(positive,loss.new_tensor([0.,.5,.9,.99,1.])).cpu().tolist() if positive.numel() else [])
        return dict(touches=int(hits.long().sum()),world_actions=int((hits>0).sum()),
                    nonzero=int((loss>0).sum()),quantiles=q,
                    below={str(z):int(((loss<=z)&(hits>0)).sum()) for z in (0.,1e-9,1e-8,1e-7,1e-6)})
