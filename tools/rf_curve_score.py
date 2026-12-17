"""Apply the frozen E12 restart score to seven selected 8015 checkpoints."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"scripts")]
from tools import rf_curve_inputs as curve
from tools import rf_long_eval as long
from tools.rf_long_summary import verify_cases
from robofidelity.rf_train import inputs, physics, require, sha

NAMES = ("fixed-192","fixed-256","fixed-320","fixed-384","fixed-448","stock-320","stock-384")


def weights(folder):
    import torch
    report = json.loads(curve.TABLE.read_bytes())
    curve.validate(report)
    selected = []
    for m in report["models"]:
        if m["name"] not in NAMES:
            continue
        h,state = curve.inspect_actor(folder,m,torch)
        require(h==m["actor"],"unexpected actor")
        keys = ("name","seed","train","source","actor","checkpoint","initial","schedule","update")
        selected.append(({k:m[k] for k in keys},state["actor"]))
    require(tuple(m["name"] for m,_ in selected)==NAMES,"wrong checkpoint order")
    return selected


def compare(row, old):
    """Match both scored cases and controls with the 50 Hz fall run."""
    require(all(row[k]==old[k] for k in ("name","seed","train","actor","checkpoint","update")),
            "different actor or update")
    return dict(all384=row["all384"]==old["all384"],**{
        k:sum(x!=y for x,y in zip(row["cases"][k],old["cases"][k][64:],strict=True))
        for k in ("first","reason")})


def movement(recorded,lane):
    """First two seconds precede every stop. Preserve early failures separately."""
    import numpy as np
    tr = recorded[0]
    sl = slice(lane*384,(lane+1)*384)
    q = tr["pose"][:100,sl,:2].cpu().numpy()
    initial = tr["q0"][sl,:2].cpu().numpy()
    valid = tr["first"][sl].cpu().numpy()>=100
    distance = np.linalg.norm(q[-1]-initial,axis=1)
    path = np.linalg.norm(np.diff(np.concatenate([initial[None],q],axis=0),axis=0),axis=-1).sum(0)
    return dict(complete_2s=int(valid.sum()),displacement_m=[float(v) if ok else None
                for v,ok in zip(distance,valid)],path_m=[float(v) if ok else None for v,ok in zip(path,valid)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True,help="new directory")
    parser.add_argument("--tmp",type=Path,required=True)
    parser.add_argument("--curve",type=Path,default=ROOT/"data/rf_curve15")
    parser.add_argument("--check-inputs",action="store_true")
    args = parser.parse_args()
    if args.check_inputs:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import torch
    torch.set_num_threads(1)
    models = weights(args.weights)
    reference = json.loads((args.curve/"summary.json").read_bytes())
    require(reference["inputs"]==sha(curve.TABLE) and reference["matrix"]==long.MATRIX and
            reference["solver"]=="fixed","wrong curve")
    checksums = {m["name"]:m["sha256"] for m in reference["models"]}
    old = {}
    for name in NAMES:
        f = args.curve/(name+".json")
        require(sha(f)==checksums[name],"curve receipt changed")
        old[name] = json.loads(f.read_bytes())
    require(args.tmp.is_dir(),"temporary root")
    if args.check_inputs:
        print("verified",len(models),"weight and rollout inputs")
        return
    require(os.getenv("CODEX_HOOK")=="0" and not os.getenv("W61_SLOTS"),"standalone run only")
    base = Path(os.getenv("RF_FIXTURE_ROOT",ROOT/"assets/go2")).resolve()
    cfg,provenance = inputs(base)
    import mujoco,mujoco_warp,warp,numpy as np
    from p02x import gpu
    from p03 import cmd_eval
    from p04.e12_eval import schedule
    require((mujoco.__version__,mujoco_warp.__version__,warp.__version__)==
            ("4.0.0","4.0.0","1.20.0"),"wrong solver stack")
    warp.config.quiet = True
    if os.getenv("WARP_CACHE_PATH"):
        warp.config.kernel_cache_dir = os.environ["WARP_CACHE_PATH"]
    config = ROOT/"data/restart_cross"
    require(sha(config/"evaluation-repair.json")==
            "6f54073a651520e90e6a49d1e44e4cccdd36471e4edf911f78abf9ff85d96894","bad schedule")
    args.out.mkdir(parents=True,exist_ok=False)
    report = dict(schema="rf.curve15.score.v1",script=sha(__file__),runner=sha(long.__file__),
                  inputs=sha(curve.TABLE),curve_sha256=sha(args.curve/"summary.json"),source=provenance,
                  seed=8015,arm="coupled",solver="fixed",training_updates=0,panel="straight",matrix=long.MATRIX,
                  device=torch.cuda.get_device_name(0),torch=str(torch.__version__),numpy=np.__version__,
                  warp=warp.__version__,mjwarp=mujoco_warp.__version__,mujoco=mujoco.__version__,
                  models=[],worlds=384*len(models))
    start = time.perf_counter()
    with patch.object(cmd_eval,"PLAN",config), physics(gpu,base,"fixed") as counts:
        matrix = schedule("straight")
        require(matrix["stop"][64:].min()>=100,"pre-stop period")
        print("running",NAMES,flush=True)
        recorded = long.rollout(cfg,models,matrix)
        report["loop_s"] = recorded[-1]
        with long.model_paths(gpu,base):
            for i,(meta,_) in enumerate(models):
                row = long.score(recorded,i,matrix,cfg,meta,args.tmp)
                row["prior"] = compare(row,old[meta["name"]])
                row["first_2s"] = movement(recorded,i)
                name = meta["name"]+".json"
                long.save(args.out,name,row)
                report["models"].append(dict(meta,all384=row["all384"],strict=row["strict"],
                                             prior=row["prior"],sha256=sha(args.out/name)))
                print(name,row["strict"],row["prior"],flush=True)
    report.update(construction_calls=counts,elapsed_s=time.perf_counter()-start)
    long.save(args.out,"summary.json",report)
    for m in report["models"]:
        verify_cases(json.loads((args.out/(m["name"]+".json")).read_bytes()))
        require(m["prior"]==dict(all384=True,first=0,reason=0),"different first termination; records retained")


if __name__=="__main__":
    main()
