"""Measure fixed per-world choices with serial GPU buckets. No training."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

import numpy as np
from assets import ROOT, verify_installed
from rf_gpu import FIELDS, options, running, samples, sha


def run(n, blocks):
    import mujoco as mj
    import mujoco_warp as mw
    from mujoco_warp._src import solver
    from p08 import v3_solver_test as fx
    import warp as wp

    if (mj.__version__, mw.__version__, wp.__version__) != ("4.2.0", "4.2.0", "1.20.0"):
        raise ValueError("expected pinned stack")
    wp.config.kernel_cache_dir = os.environ["WARP_CACHE_PATH"]
    wp.config.log_level = wp.LOG_WARNING
    wp.init()
    wp.set_device("cuda:0")
    base = ROOT/"assets/go2"
    model, _ = fx.fixture_data(base, mj)
    x = samples(n, model, base, fx.TRAJECTORY)
    fine = dict(options(n))["mix"][0] < 1e-7
    all_rows = np.ones(n, dtype=bool)
    arms = {"H": (all_rows, 10), "L": (all_rows, 5), "small": (fine, 10),
            "large": (~fine, 5), "large_full": (~fine, 10)}
    pools = {}
    for name, (keep, ticks) in arms.items():
        model.opt.timestep = .002 / ticks
        m = mw.put_model(model)
        m.opt.deterministic = mw.DeterminismType.CONSTRAINT
        m.opt.tolerance.fill_(1.e-8)
        d = mw.make_data(model, nworld=int(keep.sum()), nconmax=32, njmax=160)
        if not (solver._megakernel_supported(m) and solver._megakernel_onchip(m,d)):
            raise ValueError("on-chip eligibility changed")
        np.testing.assert_allclose(m.opt.timestep.numpy(), .002/ticks, rtol=1e-6)
        for _ in range(2):
            mw.step(m,d)
        wp.synchronize()
        with wp.ScopedCapture() as cap:
            for _ in range(ticks):
                mw.step(m,d)
        pools[name] = m,d,cap.graph

    recipes = {"base": ["H"], "low": ["L"], "split_full": ["small","large_full"],
               "split": ["small","large"]}

    def trial(name):
        for part in recipes[name]:
            m,d,_ = pools[part]
            mw.reset_data(m,d)
            for k, values in x.items():
                getattr(d,k).assign(np.ascontiguousarray(values[arms[part][0]]))
        wp.synchronize()
        graphs = [pools[p][2] for p in recipes[name]]
        t0 = time.perf_counter_ns()
        for _ in range(10):
            for g in graphs:
                wp.capture_launch(g)
        wp.synchronize()
        delay = (time.perf_counter_ns()-t0)*1e-6
        data = {}
        for part in recipes[name]:
            d = pools[part][1]
            for k in FIELDS:
                v = getattr(d,k).numpy().reshape(d.nworld,-1)
                if not np.isfinite(v).all():
                    raise ValueError("nonfinite")
                if k not in data:
                    data[k] = np.empty((n, v.shape[1]), v.dtype)
                data[k][arms[part][0]] = v
        if np.any(data["overflow"] & ~np.int64(1024)):
            raise ValueError("unexpected overflow")
        return delay, data

    ref = {name:trial(name)[1] for name in recipes}
    differences = {}
    for k in FIELDS:
        expected = np.where(fine[:,None], ref["base"][k], ref["low"][k])
        def changed(a,b):
            return int(np.count_nonzero((a.view("u1") != b.view("u1")).any(axis=1)))
        differences[k] = dict(split_vs_scatter=changed(ref["split"][k], expected),
                              same_step_split_vs_base=changed(ref["split_full"][k], ref["base"][k]),
                              coarse_vs_base=changed(ref["low"][k], ref["base"][k]))
    hashes = {name:fx.digest(values) for name,values in ref.items()}
    rows=[]
    for i in range(blocks):
        if running():
            raise RuntimeError("unexpected GPU user")
        row=[]
        for j in (0,1,3,2):
            name = list(recipes)[(i+j)%4]
            ms, data = trial(name)
            row.append([name,ms,fx.digest(data)==hashes[name]])
        if running():
            raise RuntimeError("unexpected GPU user")
        rows.append(row)
    by_key = [{k:ms for k,ms,_ in row} for row in rows]
    return dict(schema="rf.split.v1", n=n, fine=int(fine.sum()), source=sha(__file__),
                input_code=sha(ROOT/"tools/rf_gpu.py"), solver=sha(solver.__file__), gpu=wp.get_device().name,
                inputs=fx.digest(x), mask=hashlib.sha256(fine.tobytes()).hexdigest(),
                versions=[mj.__version__,mw.__version__,wp.__version__], flags=2, tolerance=1e-8,
                diagnostics=differences, endpoint=hashes,
                warnings={k:int((v["overflow"]!=0).sum()) for k,v in ref.items()},
                timings={k:dict(median_ms=statistics.median(t[k] for t in by_key),
                    median_saving_pct=statistics.median(100*(1-t[k]/t["base"]) for t in by_key),
                    faster_blocks=sum(t[k]<t["base"] for t in by_key)) for k in recipes},
                columns=["name","ms","endpoint_matches_untimed"],blocks=rows,
                scope="20ms cold start action; serial 2ms buckets on one stream. Excludes assignment, "
                      "packing, observation readback, policy and update. No training or quality claim.")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worlds",type=int,required=True,choices=(512,2048,4096))
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    sys.path.insert(0,str(ROOT/"scripts"))
    for package in ("go2-inputs.zip","learning-panels.zip"):
        verify_installed(package)
    result=run(args.worlds,16)
    with args.out.open("x",encoding="utf8") as f:
        json.dump(result,f,indent=1,allow_nan=False)
        f.write("\n")
    print(result["timings"],flush=True)
