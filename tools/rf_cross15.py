"""Re-evaluate both verified 8015 actors in the stock solver. No training."""
import argparse
from pathlib import Path
import os
import time
from unittest.mock import patch
import rf_long_eval as ev


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tmp", type=Path)
    a=p.parse_args()
    import numpy as np
    import torch, warp, mujoco, mujoco_warp
    from p02x import gpu
    from p03 import cmd_eval
    from p04.e12_eval import schedule
    base=ev.ROOT/"assets/go2"
    cfg, source=ev.inputs(base)
    ev.require(os.getenv("CODEX_HOOK")=="0" and not os.getenv("W61_SLOTS"), "independent job only")
    ev.require((warp.__version__,mujoco.__version__,mujoco_warp.__version__)==
               ("1.20.0","4.0.0","4.0.0"),"unexpected stack")
    torch.set_num_threads(1)
    warp.config.quiet=True
    warp.config.kernel_cache_dir=os.environ["WARP_CACHE_PATH"]
    actors=ev.models(a.weights,[8015])
    a.out.mkdir(parents=True,exist_ok=False)
    report=dict(schema="rf-8015-stock-eval", solver="stock", matrix=ev.MATRIX,
                script=ev.sha(__file__), panel_script=ev.sha(ev.__file__),source=source,
                device=torch.cuda.get_device_name(0),torch=str(torch.__version__),numpy=np.__version__,
                mjwarp=mujoco_warp.__version__,warp=warp.__version__,mujoco=mujoco.__version__,
                training_updates=0,models=[])
    start=time.perf_counter()
    with patch.object(cmd_eval,"PLAN",ev.ROOT/"data/restart_cross"), ev.physics(gpu,base,"stock") as counts:
        matrix=schedule("straight")
        recorded=ev.rollout(cfg,actors,matrix)
        with ev.model_paths(gpu,base):
            for lane,(meta,_) in enumerate(actors):
                row=ev.score(recorded,lane,matrix,cfg,meta,a.tmp)
                file=meta["name"]+".json"
                ev.save(a.out,file,row)
                report["models"].append(dict(meta,strict=row["strict"],all384=row["all384"],
                                             sha256=ev.sha(a.out/file)))
                print(file,row["strict"],row["all384"],flush=True)
    report.update(construction_calls=counts,elapsed_s=time.perf_counter()-start)
    ev.save(a.out,"summary.json",report)


if __name__=="__main__":
    main()
