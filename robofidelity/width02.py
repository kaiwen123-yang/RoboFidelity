"""Independent warp budgets for the existing guarded contact solver. Fixed uniform policy quotas only."""
from __future__ import annotations

import ctypes as ct
import subprocess

from robofidelity import residual26
from tools.rf_pool import check,sha

QUOTAS=(128,192,256)


def ordered(sub,quota):
    """Prioritize exactly k positions from each policy without sorting across neighbours."""
    import torch as t
    check(quota in QUOTAS and sub.ndim==1 and len(sub)>0 and len(sub)%512==0,"quota")
    groups=len(sub)//512
    x=t.argsort(sub.view(groups,512),dim=1,descending=True,stable=True)
    x=x+512*t.arange(groups,device=sub.device)[:,None]
    return t.cat([x[:,:quota].reshape(-1),x[:,quota:].reshape(-1)]).int()


def source():
    """Use the two original device functions verbatim. Only the host launches and offsets differ."""
    files=residual26.generate()
    g=files["guard26.cu"]
    marker='extern "C" int rf_residual26('
    check(g.count(marker)==1,"frozen CUDA entry")
    entry=marker+g.split(marker)[1].split("    if(mode==0){")[0]
    check(entry.endswith("    const auto s=(cudaStream_t)stream;\n") and
          entry.count("void* stream) {")==1,"CUDA ABI")
    entry=entry.replace("int rf_residual26(","int rf_budget02(").replace("void* stream) {","void* stream,int k) {")
    extra=r"""
    if(!order || (k!=128 && k!=192 && k!=256) || (mode!=3 && mode!=4))
        return int(cudaErrorInvalidValue);
    const int first=(n/512)*k;
    if(mode==3) {
        const int rest=n-first;
        rf26::scalar<<<(rest+255)/256,256,0,s>>>(m,j,order+first,rest,tape,flags);
    } else {
        rf26::warp<<<first,32,0,s>>>(m,j,order,tape,flags);
    }
    return cudaGetLastError();
}
"""
    files["guard26.cu"]=g+"\n"+entry+extra
    return files


def build(folder):
    files=source()
    for k,s in files.items():
        (folder/k).write_text(s,encoding="utf8")
    cmd=["nvcc","-std=c++17","-O3","-arch=sm_120","--fmad=false","--shared",
         "-Xcompiler=-fPIC","--cudart=shared","-Xptxas=-v","guard26.cu","-o","width02.so"]
    with (folder/"compiler.txt").open("xb") as stream:
        subprocess.run(cmd,cwd=folder,stdout=stream,stderr=stream,check=True)
    return dict(eligible=True,args=cmd,binary=sha(folder/"width02.so"),
                sources={k:sha(folder/k) for k in files},compiler=sha(folder/"compiler.txt"))


def api(path):
    pointer=ct.c_void_p
    function=ct.CDLL(str(path)).rf_budget02
    function.argtypes=[pointer,ct.c_int,ct.c_int]+[pointer]*14+[ct.c_int]+[ct.c_float]*3+[pointer]*3+[ct.c_int]
    function.restype=ct.c_int
    return function


class Width:
    """Map streams 3 and 4 to the new split. Keep the exact original guard and fallback."""
    def __init__(self,sim,path,k):
        check(k in QUOTAS and sim.solver.setting=="seven" and sim.route=="low_first"
              and sim.private_quota is not None and bool((sim.private_quota==k).all()),"launch scope")
        self.sim=sim
        self.old=sim.solver.lib.rf_residual26
        self.old_order=sim.solver.private_order
        self.k=k
        self.kernel=api(path)
        self.live=False
        self.ordered=None
        self.counts={3:0,4:0,5:0}

    def arrange(self,sub):
        check(sub is self.sim.sub and self.live and self.ordered is None,"unexpected order")
        self.ordered=ordered(sub,self.k)
        return self.ordered

    def call(self,*args):
        check(len(args)==24 and self.live and self.ordered is not None and args[1]==self.sim.n and
              args[3].value==self.ordered.data_ptr() and args[4].value==self.sim.sub.data_ptr(),
              "same solver inputs")
        mode=args[2]
        check(mode in self.counts,"paired dispatch")
        self.counts[mode]+=1
        if mode==5:
            check(len(set(self.counts.values()))==1,"guard before the two solvers")
            self.ordered=None
            return self.old(*args)
        return self.kernel(*args,self.k)

    def activate(self):
        check(not self.live and self.ordered is None,"double install")
        self.live=True
        self.sim.solver.lib.rf_residual26=self.call
        self.sim.solver.private_order=self.arrange

    def restore(self):
        check(self.live and self.ordered is None and len(set(self.counts.values()))==1,"unfinished action")
        self.sim.solver.lib.rf_residual26=self.old
        self.sim.solver.private_order=self.old_order
        self.live=False
