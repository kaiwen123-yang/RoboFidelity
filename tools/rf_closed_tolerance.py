"""Fixed-policy Go2 closed-loop sensitivity to the actual Newton tolerance.
Full 12s histories are simulated separately, with an unchanged 0.2ms grid.
"""
import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rf_curve_eval as curve
from robofidelity.rf_train import require, sha

TOLS=(8,6,10,4)
NAMES=("fixed-320","fixed-384","fixed-448","fixed-512","stock-384","stock-512")


def contrast(a,b):
    f,g=[np.asarray(row["cases"]["first"]) for row in (a,b)]
    fa,fb=[np.asarray(row["cases"]["reason"]) & 1 != 0 for row in (a,b)]
    return dict(added=int((fb & ~fa).sum()), removed=int((fa & ~fb).sum()),
                both=int((fa & fb).sum()), different_time=int(((f!=g)&fa&fb).sum()),
                median_abs_time_s=float(np.median(abs(f[fa&fb]-g[fa&fb]))*.02) if (fa&fb).any() else None)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    require(not args.out.exists() and os.getenv("CODEX_HOOK")=="0" and not os.getenv("W61_SLOTS"), "new run only")
    import torch,mujoco,mujoco_warp,warp
    from p02x import gpu
    from p03 import cmd_eval
    from p04.e12_eval import schedule
    require((mujoco.__version__,mujoco_warp.__version__,warp.__version__)==
            ("4.0.0","4.0.0","1.20.0"), "wrong runtime")
    warp.config.quiet=True
    warp.config.kernel_cache_dir=os.environ["WARP_CACHE_PATH"]
    torch.set_num_threads(1)
    base=curve.ROOT/"assets/go2"
    cfg,identity=curve.inputs(base)
    models={m["name"]:(m,state) for m,state in curve.actors(args.weights)}
    tasks=[models[key] for key in NAMES for _ in TOLS]
    vector=np.repeat(np.tile(np.power(10.,-np.array(TOLS)),len(NAMES)),384).astype("f4")
    report=dict(schema="rf-closed-tolerance-1", device=torch.cuda.get_device_name(0),
                script=sha(__file__),input=identity,runner=sha(curve.__file__),
                matrix=curve.long.MATRIX,solver="fixed",training_updates=0,dt=.0002,
                exponents=TOLS,arms={},contrasts={},matched_baselines={})
    with curve.physics(gpu,base,"fixed") as calls, patch.object(cmd_eval,"PLAN",curve.ROOT/"data/restart_cross"):
        matrix=schedule("straight")
        make=gpu.make
        def assigned(n,initial):
            require(n==len(vector),"wrong world count")
            values=make(n,initial)
            m=values[1]
            m.opt.tolerance=warp.array(vector,dtype=warp.float32)
            np.testing.assert_array_equal(m.opt.tolerance.numpy(),vector)
            np.testing.assert_allclose(m.opt.ls_tolerance.numpy(),.01,rtol=1e-6)
            return values
        with patch.object(gpu,"make",assigned):
            trace,limits,elapsed=curve.rollout(cfg,tasks,matrix)
        report.update(calls=calls,loop_s=elapsed)
        for i,key in enumerate(NAMES):
            rows=report["arms"][key]={}
            for j,power in enumerate(TOLS):
                lane=i*len(TOLS)+j
                row=curve.describe(tasks[lane][0],trace,limits,matrix,cfg,lane)
                rows[str(power)]=row
            previous=json.loads((curve.ROOT/f"data/rf_curve15/{key}.json").read_bytes())
            report["matched_baselines"][key]=rows["8"]["trace_sha256"]==previous["trace_sha256"]
            report["contrasts"][key]={k:contrast(rows["8"],row) for k,row in rows.items() if k!="8"}
            print(key,report["matched_baselines"][key],[row["all384"]["fall"] for row in rows.values()],flush=True)
    with args.out.open("x") as f:
        json.dump(report,f,allow_nan=False,separators=(",",":"))
        f.write("\n")
    require(all(report["matched_baselines"].values()),"baseline mismatch retained")


if __name__=="__main__":
    main()
