"""Compact the conservative self-contact guard grid, preserving every active pose and pair."""
from __future__ import annotations

import ctypes as ct
from pathlib import Path
import subprocess

from robofidelity import residual26, budget27
from tools.rf_pool import check,sha


def coordinates(slot, band, high):
    """Exact host description of the extra grid. 'high' is the private ordered fine prefix."""
    check(0 <= slot < 4*len(high) and 0 <= band < 40, "grid")
    if band < 20:
        return slot,band
    return high[slot//4],20+4*(band-20)+slot%4


def source():
    # Keep the original expression order, margins, pair enumeration and flag combination.
    files=residual26.generate()
    full=files["guard26.cu"]
    body=full.split("__global__ void scalar(",1)[0]
    check(body.count("__global__ void guard(")==1 and "namespace rf26 {" in body,"guard source")
    prefix,fn=body.split("__global__ void guard(")
    args="const M* m,int n,const int* sub,const float* tape,const int* it,int* flags"
    check(fn.startswith(args+") {"),"ABI")
    original="const int i=(blockIdx.x*blockDim.x+threadIdx.x)/32, g=threadIdx.x&31, t=blockIdx.y;"
    check(fn.count(original)==1,"guard mapping changed")
    optimized=fn.replace(args,args+",const int* fine",1).replace(original,
        """const int slot=(blockIdx.x*blockDim.x+threadIdx.x)/32, g=threadIdx.x&31, band=blockIdx.y;
    if(slot>=n)return;
    const int i=band<20?slot:fine[slot/4];
    const int t=band<20?band:20+4*(band-20)+slot%4;""")
    generated=prefix+"__global__ void guard("+fn+"\n__global__ void compact("+optimized+r"""
}
extern "C" int rf_grid02(const void* model,int n,int packed,const int* fine,const int* sub,
                         const float* tape,const int* it,int* flags,void* stream) {
    if(!model||!fine||!sub||!tape||!it||!flags||n<=0||n%512)return int(cudaErrorInvalidValue);
    auto m=static_cast<const rf26::M*>(model);
    auto s=reinterpret_cast<cudaStream_t>(stream);
    if(packed)
        rf26::compact<<<dim3(n/8,40),256,0,s>>>(m,n,sub,tape,it,flags,fine);
    else
        rf26::guard<<<dim3(n/8,100),256,0,s>>>(m,n,sub,tape,it,flags);
    return cudaGetLastError();
}
"""
    files.pop("guard26.cu")
    files["grid02.cu"]=generated
    return files


def build(folder):
    files=source()
    for key,text in files.items():
        (folder/key).write_text(text,encoding="utf8")
    cmd=["nvcc","-std=c++17","-O3","-arch=sm_120","--fmad=false","--shared",
         "-Xcompiler=-fPIC","--cudart=shared","-Xptxas=-v","grid02.cu","-o","grid02.so"]
    with (folder/"compiler.txt").open("xb") as log:
        subprocess.run(cmd,cwd=folder,stdout=log,stderr=log,check=True)
    return dict(eligible=True,binary=sha(folder/"grid02.so"),compile_command=cmd,
                sources={k:sha(folder/k) for k in files},compiler=sha(folder/"compiler.txt"))


def interface(lib):
    func=ct.CDLL(str(lib)).rf_grid02
    func.argtypes=[ct.c_void_p,ct.c_int,ct.c_int]+[ct.c_void_p]*6
    func.restype=ct.c_int
    return func


def eligible_order(t,sub):
    """Only the strict 128-out-of-512 two-level case is admissible."""
    q=sub.view(-1,512)
    return bool((((q==2)|(q==10)).all(1)&((q==10).sum(1)==128)).all())


def bind(sim,lib,allow_cache=False):
    """Replace *only* the post-Newton guard launch. The two solvers stay in the original library."""
    t=sim.tt
    solver=sim.solver
    call=interface(lib)
    original=solver.lib.rf_checked26
    original_order=budget27.private_order
    chosen=None
    last_version=None
    approved=False
    sim.grid_counts={"used":0,"original":0,"orders":0}

    def prepare(sub):
        nonlocal chosen,last_version,approved
        check(sub is sim.sub,"mutable request buffer")
        version=sub._version
        if version!=last_version or not allow_cache:
            chosen=original_order(sub)
            # An explicit check before launching is mandatory for previously unseen assignments.
            # Repeated actions share one immutable mask until sub.copy_ updates its version.
            if version!=last_version:
                approved=eligible_order(t,sub)
                last_version=version
            sim.grid_counts["orders"]+=1
        return chosen

    def dispatch(*args):
        if args[2]!=5:
            return original(*args)
        if not approved:
            sim.grid_counts["original"]+=1
            return original(*args)
        check(len(args)==18 and chosen is not None and last_version==sim.sub._version and
              args[3].value==chosen.data_ptr() and args[4].value==sim.sub.data_ptr(),
              "scope of the grid proof")
        sim.grid_counts["used"]+=1
        return call(args[0],args[1],1,args[3],args[4],args[15],args[14],args[16],args[17])

    solver.private_order=prepare
    solver.lib.rf_checked26=dispatch
