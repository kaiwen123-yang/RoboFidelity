"""Cross-check membership and quantify the overlap of device intervals, not SM occupancy."""
from contextlib import contextmanager
from pathlib import Path
from statistics import median
from unittest.mock import patch
import os
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools import rf_accel_slots as slots,rf_fuse_exec as execution
from tools.rf_accel_probe import masks,observe
from tools.rf_speed_trace import t,wp,init,fit,gpu,bank,cold,check,save,digest,load
from tools.rf_fuse_probe import equal
from robofidelity import fuse_line


def membership(root):
    before=root.parent/"accel20/results/slots-1.json"
    original=load(before)
    check(original["source"]==digest(slots.__file__) and original["exact"],"unverified baseline")
    old=fit.physics
    @contextmanager
    def fused(*args,**kwargs):
        with old(*args,**kwargs) as hooks,fuse_line.install("mvjt") as extra:
            yield hooks
        # The original guard inspects exactly three keys on exit.
        hooks["line"]=extra
    with patch.object(fit,"physics",fused),patch.object(slots.world,"SharedStep",execution.implementation(root,"dual")):
        slots.run(root,"slots-dual",original["seed"])
    dest=root/"results/slots-dual.json"
    result=load(dest)
    check(result["exact"] and result["reference"]==original["reference"],"old solo reference")
    for x,y in zip(result["frames"],original["frames"],strict=True):
        check(x["rows"]==y["rows"] and x["roster"]==y["roster"],"membership")
    save(root/"results/slots-audit.json",dict(original= digest(before),cross=digest(dest),
         policies=len(result["ticks"]),identities=sum(result["ticks"].values()),exact=True,source=digest(__file__),
         layout=digest(execution.__file__),solver=digest(fuse_line.__file__)))


def intervals(root):
    base,cfg=init()
    with t.no_grad(),fit.physics(gpu,base,"fixed"),fuse_line.install("mvjt"):
        results=[]
        graphs={k:execution.implementation(root,k)(4096,cfg,"split") for k in ("two","dual")}
        # Mark each private stream with CUDA events before/after its complete 10-feedback path.
        def wrap(step,left,right):
            def run(*args):
                left.record()
                out=step(*args)
                right.record()
                return out
            return run
        for b in range(10):
            mask=masks(4096,989901+b,1)[0]
            x=bank(4096,989001+b,2)
            order=("two","dual") if b%2==0 else ("dual","two")
            row={}
            ends={}
            for mode in order:
                sim=graphs[mode]
                a,c=sim.parts[0][0],sim.parts[1][0]
                evt=[t.cuda.Event(enable_timing=True) for _ in range(6)]
                # Allocate CUDA event handles outside the measured interval.
                for marker in evt:marker.record()
                cold(sim,x)
                wp.synchronize()
                with patch.object(a,"step",wrap(a.step,*evt[1:3])),patch.object(c,"step",wrap(c.step,*evt[3:5])):
                    evt[0].record()
                    out=sim.execute(x[2][0],x[3],x[4],mask)
                    evt[5].record()
                evt[5].synchronize()
                ends[mode]=observe(sim,out)
                hs,he,ls,le,wall=[evt[0].elapsed_time(e) for e in evt[1:]]
                wait=max(0,min(he,le)-max(hs,ls))
                check(min(hs,ls)>=0 and wall>=max(he,le) and he>=hs and le>=ls,"event order")
                row[mode]=dict(high=[hs,he],low=[ls,le],overlap_ms=wait,action_ms=wall,
                               outside_ms=wall-(he-hs)-(le-ls)+wait)
            check(not equal(ends["two"],ends["dual"]) and row["two"]["overlap_ms"]==0,"dual drift")
            results.append(row)
            print("pair",b,row,flush=True)
    save(root/"results/intervals.json",dict(rows=results,median_overlap_ms=median(r["dual"]["overlap_ms"] for r in results),
         source=digest(__file__),solver=digest(fuse_line.__file__),route=digest(execution.__file__),
         scope="CUDA event brackets include waits, CPU submission and contention; not proof of SM concurrency"))


if __name__=="__main__":
    root=Path(sys.argv[1])
    check(os.environ.get("CODEX_HOOK")=="0" and __debug__,"environment")
    if sys.argv[2]=="members":membership(root)
    elif sys.argv[2]=="intervals":intervals(root)
    else:raise ValueError("invalid experiment")
