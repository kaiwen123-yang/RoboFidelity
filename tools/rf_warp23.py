"""Paired action-level Warp vs scalar experiment. No training or E12 credit."""
import os
from pathlib import Path
import sys
from statistics import median
import subprocess
import torch as t

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from tools.rf_pool import sha,check,write
from tools.rf_route_mix22 import Bench,pointers,stream,difference,masks,signature,FIELDS
from tools.rf_route22 import STATE,MASK


class Pair(Bench):
    cooperative=False

    def launch(self,sub,x,out,indexed=False):
        if not self.cooperative:
            return super().launch(sub,x,out)
        rc=self.lib.rf_warp23(self.model,len(sub),*pointers([sub,*x,*out]),stream())
        check(rc==0,"warp launch error "+str(rc))

    def measure(self,mode,sub,timed=False):
        self.cooperative=mode=="warp"
        return self.run("original",sub,0,timed)


def probe(b,sub,order):
    ref=b.measure("scalar",sub)
    candidate=b.measure("warp",sub)
    again=b.measure("warp",sub)
    for x in [*ref,*candidate,*again]:
        check(bool(t.isfinite(x).all()),"nonfinite output")
    first=difference(ref,candidate)
    repeat=difference(candidate,again)
    bad=int((candidate[-1]<0).sum())
    near=int(((candidate[-2]<=1e-3)|(ref[-2]<=1e-3)).sum())
    samples={k:[] for k in order}
    # Collect raw costs also for a rejected kernel, but never give it speed credit.
    for i in range(8):
        for k in (order if i%2==0 else order[::-1]):
            record=b.measure(k,sub,True)
            if i>=2:
                samples[k].append(record[0])
    med={k:median(v) for k,v in samples.items()}
    exact=not (first or repeat or bad or near)
    return dict(first=first,repeat=repeat,bad=bad,near_plane=near,eligible=exact,
        reference=[signature(x)for x in ref],actual=[signature(x)for x in candidate],
        max_abs=[(x.double()-y.double()).abs().max().item()for x,y in zip(ref,candidate,strict=True)],
        newton=[int(x[-1].sum())for x in (ref,candidate)],mask=signature(sub),
        ms=samples,median_ms=med,gain=med["scalar"]/med["warp"] if exact else None)


def run(root):
    source=root.parent/"next22/a/step-cpu.npz"
    history=root.parent/"route22/inputs/s1-both.bin"
    check(sha(source)==STATE and sha(history)==MASK,"input")
    check(not subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader,nounits"]).strip(),"foreign GPU")
    t.set_num_threads(1)
    history=history.read_bytes()
    for fma in ("true","false"):
        binary=root/"lib"/("warp-"+fma+".so")
        rows={}
        dest=root/("warp-"+fma+".json")
        check(not dest.exists(),"preserve old run")
        for n in (4096,16384,32768):
            b=Pair(binary,source,n)
            real=t.from_numpy(masks(n,history)["late"]).cuda()
            uniform=lambda x:t.full((n,),x,dtype=t.int32,device="cuda")
            cases={"all10":uniform(10),"all2":uniform(2),"all1":uniform(1),
                   "late10_2":t.where(real,uniform(10),uniform(2)),
                   "late2_1":t.where(real,uniform(2),uniform(1))}
            for block in (1,2):
                modes=["scalar","warp"]
                for name in (list(cases) if block==1 else reversed(cases)):
                    key=f"{n}-{name}-{block}"
                    v=probe(b,cases[name],modes if block==1 else modes[::-1])
                    rows[key]=v
                    print(fma,key,v["first"],v["median_ms"],v["gain"],flush=True)
        write(dest,dict(fma=fma,card=t.cuda.get_device_name(0),source=sha(REPO/"robofidelity/warp23.cu"),
            binary=sha(binary),script=sha(Path(__file__)),reference=sha(REPO/"robofidelity/go2_fast.h"),
            states=STATE,history=MASK,fields=FIELDS,rows=rows,
            scope="Single 20 ms action on 192 recycled Go2 starts, fixed foot-plane domain. No quality/trajectory claim."))


if __name__=="__main__":
    check(__debug__ and os.getenv("CODEX_HOOK")=="0","isolation")
    run(Path(sys.argv[1]).resolve())
