"""Frozen policies under a whole-batch timestep schedule. Straight E12 panel only."""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import time
from unittest.mock import patch

import rf_long_eval as ev


def fine_steps(mode):
    return [i for i in range(600) if mode=="base" or (mode=="periodic" and i%4==0) or
            (mode=="clustered" and i%16 in (4,5,6,7))]


@contextmanager
def clock_mode(mode):
    from p03 import cmd_common
    import torch
    fine=set(fine_steps(mode))
    clocks=[]
    class TimedPlant(cmd_common.Plant):
        def __init__(self,*a,**kw):
            super().__init__(*a,**kw)
            self.action_index=0
            self.h_graph=self.graph
            self.alive=torch.ones(self.n,device="cuda",dtype=torch.bool)
            with self.wp.ScopedCapture() as cap:
                for _ in range(5):
                    self.mw.step(self.model,self.data)
            self.l_graph=cap.graph

        def step(self,action,bias,down):
            high=self.action_index in fine
            self.model.opt.timestep.fill_(.0002 if high else .0004)
            self.graph=self.h_graph if high else self.l_graph
            self.action_index+=1
            result=super().step(action,bias,down)
            self.alive &= ~(result[1]|result[2]|result[3])
            if self.action_index in (32,600):
                times=self.wp.to_torch(self.data.time).flatten()[self.alive]
                err=float((times-.02*self.action_index).abs().max())
                ev.require(err<.012,"simulation clock drift")
                clocks.append([self.action_index,len(times),err])
            return result

    with patch.object(cmd_common,"Plant",TimedPlant):
        yield clocks


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--tmp",type=Path)
    p.add_argument("--mode",choices=("base","low","periodic","clustered"),required=True)
    args=p.parse_args()
    import torch,mujoco,mujoco_warp,warp
    from p02x import gpu
    from p03 import cmd_eval
    from p04.e12_eval import schedule
    ev.require(os.getenv("CODEX_HOOK")=="0" and not os.getenv("W61_SLOTS"),"independent run only")
    ev.require((mujoco.__version__,mujoco_warp.__version__,warp.__version__)==
               ("4.0.0","4.0.0","1.20.0"), "unexpected stack")
    torch.set_num_threads(1)
    warp.config.quiet=True
    warp.config.kernel_cache_dir=os.environ["WARP_CACHE_PATH"]
    base=ev.ROOT/"assets/go2"
    cfg,src=ev.inputs(base)
    trials=ev.models(args.weights,range(8011,8017))
    fine=fine_steps(args.mode)
    substeps=50*(600+len(fine))
    args.out.mkdir(parents=True,exist_ok=False)
    report=dict(schema="rf-temporal-eval-1",mode=args.mode,script=ev.sha(__file__),
                runner=ev.sha(ev.__file__),source=src,device=torch.cuda.get_device_name(0),
                solver="fixed",panel="straight",matrix=ev.MATRIX,training_updates=0,
                fine_indices=fine,physics_steps_per_world=substeps,
                warm_start="retained across changes",force="final pre-integration solve per 2ms",
                worlds=384*len(trials),actors=[])
    start=time.perf_counter()
    with patch.object(cmd_eval,"PLAN",ev.ROOT/"data/restart_cross"),ev.physics(gpu,base,"fixed") as counts:
        matrix=schedule("straight")
        with clock_mode(args.mode) as times:
            trace=ev.rollout(cfg,trials,matrix)
        ev.require(len(times)==2,"missing simulation clocks")
        report["clocks"]=times
        report["loop_s"]=trace[-1]
        with ev.model_paths(gpu,base):
            for lane,(meta,_) in enumerate(trials):
                row=ev.score(trace,lane,matrix,cfg,meta,args.tmp)
                row.update(physics_steps_including_excluded_tail=384*substeps,timing_mode=args.mode)
                file=meta["name"]+".json"
                ev.save(args.out,file,row)
                print(args.mode,meta["name"],row["strict"],row["all384"],flush=True)
                report["actors"].append(dict(meta,sha256=ev.sha(args.out/file),
                                            strict=row["strict"],all384=row["all384"]))
    report.update(calls=counts,elapsed_s=time.perf_counter()-start)
    ev.save(args.out,"summary.json",report)


if __name__=="__main__":
    main()
