"""CUDA timestamps on separate mixed graphs. Never instrument a live trainer."""
from collections import Counter
from pathlib import Path
from statistics import median
from unittest.mock import patch
import ctypes as ct
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools.rf_speed_trace import Markers,wp,t,init,fit,gpu,bank,cold,check,save,digest,mw
from tools.rf_accel_probe import masks,observe
from tools.rf_fuse_probe import equal
from tools.rf_accel_world import SharedStep
from robofidelity import fuse_line

BEGIN,LINE,CORE,STOP,END=range(5)


def parse(raw):
    check(len(raw)>0 and all(x[0]<=y[0] for x,y in zip(raw,raw[1:])),"timer order")
    steps=[]
    partial=None
    for stamp,tag,remain in raw:
        if tag==BEGIN:
            check(partial is None,"nested step")
            partial=dict(width=(1024 if len(steps)%10<5 else 4096),iterations=[])
            begin=stamp
            state=BEGIN
        elif tag==LINE:
            check(state in (BEGIN,STOP) and 0<remain<=partial["width"],"line")
            line=stamp
            active=remain
            state=LINE
        elif tag==CORE:
            check(state==LINE,"tile")
            core=stamp
            state=CORE
        elif tag==STOP:
            check(state==CORE,"stop")
            partial["iterations"].append([active,core-line,stamp-core])
            state=STOP
        elif tag==END:
            check(state==STOP and partial["iterations"][0][0]==partial["width"],"step dispatch")
            partial["ns"]=stamp-begin
            steps.append(partial)
            partial=None
        else:
            raise ValueError("unknown tag")
    check(len(steps)==100 and partial is None,"feedback count")
    return steps


def report(steps):
    result={}
    for width in (1024,4096):
        rows=[r for r in steps if r["width"]==width]
        totals=[r["ns"] for r in rows]
        def line(r):
            return sum(p+c for _,p,c in r["iterations"])
        result[str(width)]=dict(n=len(rows),step_us=median(totals)/1000,
            line_us=median(line(r) for r in rows)/1000,
            median_line_share=median(line(r)/r["ns"] for r in rows),
            iterations=median(len(r["iterations"]) for r in rows),
            pooled_line_share=sum(map(line,rows))/sum(totals),
            pooled_ns=sum(totals))
    prefix=result["1024"]["step_us"]
    suffix=result["4096"]["step_us"]
    result["prefix_median_component_share"]=prefix/(prefix+suffix)
    return result


def capture(sim,buf):
    from mujoco_warp._src import solver as s
    original=s._solver_iteration
    search=s._linesearch
    tiled=wp.launch_tiled
    def mark(tag,ptr=None):
        status=buf.fn(buf.buffer.data_ptr(),buf.count.data_ptr(),len(buf.buffer),tag,ptr,buf.stream.cuda_stream)
        check(status==0,"timer")
    def start(*a,**kw):
        count=kw["nsolving"] if "nsolving" in kw else a[3]
        mark(LINE,count.ptr)
        return original(*a,**kw)
    def ls(*a,**kw):
        def core(*args,**kwargs):
            mark(CORE)
            return tiled(*args,**kwargs)
        with patch.object(wp,"launch_tiled",core):
            out=search(*a,**kw)
        mark(STOP)
        return out
    with patch.object(s,"_solver_iteration",start),patch.object(s,"_linesearch",ls):
        with wp.ScopedCapture() as cap:
            for p in (sim.first,sim.all):
                for _ in range(5):
                    mark(BEGIN)
                    mw.step(p.model,p.data)
                    mark(END)
    return cap.graph


def run(root,label):
    base,cfg=init()
    buf=Markers(root)
    dest=root/"results"/(label+".json")
    check(not dest.exists(),"duplicate")
    cases={}
    with t.no_grad():
        for mode in ("fixed","mv","mvjt"):
            with fit.physics(gpu,base,"fixed"),fuse_line.install(mode):
                sim=SharedStep(4096,cfg,"split")
                graph=capture(sim,buf)
            steps=[]
            for i in range(3):
                data=bank(4096,983471+i,2)
                mask=masks(4096,983701+i,1)[0]
                old=sim.all.graph
                current=[]
                for variant in (old,graph):
                    cold(sim,data)
                    buf.count.zero_()
                    sim.all.graph=variant
                    out=sim.execute(data[2][0],data[3],data[4],mask)
                    current.append({k:v.clone() for k,v in observe(sim,out).items()})
                wp.synchronize()
                sim.all.graph=old
                check(not equal(*current),"instrumentation changed state")
                if mode=="fixed":
                    if i==0:refs=[]
                    refs.append(current[0])
                else:
                    check(not equal(refs[i],current[0]),"variant drift")
                count=int(buf.count.item())
                check(0<count<len(buf.buffer),"timer capacity")
                steps.extend(parse(buf.buffer[:count].cpu().tolist()))
            cases[mode]=dict(summary=report(steps),steps=steps)
            print(mode,cases[mode]["summary"],flush=True)
    save(dest,dict(schema="rf.fuse.trace.1",source=digest(__file__),solver=digest(fuse_line.__file__),
       stamp=digest(ROOT/"robofidelity/speed_stamp.cu"),cases=cases,
       scope="3 actions per mode, sequential, instrumented and shared GPU; not a throughput comparison"))


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2])
