"""Stage 3 hardware opportunity: choose entire 20 ms instants instead of splitting worlds.
Matched open-loop sequence with no data-dependent selector, no learning.
"""
import argparse
from pathlib import Path
import os
import sys
import statistics
import time
import json

import numpy as np
from assets import ROOT, verify_installed
from rf_gpu import running, sha

TIMES = {"base":list(range(32)), "coarse":[], "periodic":list(range(0,32,4)),
         "clustered":[4,5,6,7,20,21,22,23]}


def run(n,blocks):
    import warp as wp
    import mujoco as mj
    import mujoco_warp as mw
    from p08 import v3_solver_test as fx
    from mujoco_warp._src import solver
    assert (mj.__version__,mw.__version__,wp.__version__)==("4.2.0","4.2.0","1.20.0")
    wp.config.kernel_cache_dir=os.environ["WARP_CACHE_PATH"]
    wp.config.log_level=wp.LOG_WARNING
    wp.init()
    wp.set_device("cuda:0")
    base=ROOT/"assets/go2"
    native,_=fx.fixture_data(base,mj)
    ids=np.random.default_rng(62138).permutation(288*32)[:n]
    t,j=ids//32,ids%32
    archive=ROOT/"assets/panels/sensitivity_sync.npz"
    with np.load(archive,allow_pickle=False) as z,np.load(base/fx.TRAJECTORY) as tr:
        q,v=z["Hq"][t,j],z["Hv"][t,j]
        raw=z["raw"][t[None,:]+np.arange(1,33)[:,None],j[None,:]]
        u=tr["control"][0,8:20].astype("f4")+np.tanh(raw)*np.array([.18,.32,.4]*4,dtype="f4")
        u[:,:,::3]+=z["plan"][j,6][None,:,None]
        np.clip(u,*native.actuator_ctrlrange.T,out=u)
        f=np.zeros((n,native.nbody,6),dtype="f4")
        f[:,native.body("trunk").id,2]=-z["plan"][j,5]
    controls=[wp.array(a,dtype=wp.float32) for a in u]
    m=mw.put_model(native)
    m.opt.deterministic=mw.DeterminismType.CONSTRAINT
    m.opt.tolerance.fill_(1e-8)
    d=mw.make_data(native,nworld=n,nconmax=32,njmax=160)
    assert solver._megakernel_supported(m) and solver._megakernel_onchip(m,d)
    def reset():
        mw.reset_data(m,d)
        d.qpos.assign(q)
        d.qvel.assign(v)
        d.xfrc_applied.assign(f)
        wp.copy(d.ctrl,controls[0])
        wp.synchronize()
    graphs={}
    for steps in (5,10):
        reset()
        m.opt.timestep.fill_(.002/steps)
        mw.step(m,d)
        wp.synchronize()
        with wp.ScopedCapture() as cap:
            for _ in range(steps):
                mw.step(m,d)
        graphs[steps]=cap.graph

    def measure(name):
        reset()
        fine=TIMES[name]
        t0=time.perf_counter_ns()
        for t,control in enumerate(controls):
            ticks=10 if t in fine else 5
            m.opt.timestep.fill_(.002/ticks)
            wp.copy(d.ctrl,control)
            for _ in range(10):
                wp.capture_launch(graphs[ticks])
        wp.synchronize()
        wall_ms=(time.perf_counter_ns()-t0)/1e6
        fields={k:getattr(d,k).numpy().copy() for k in ("qpos","qvel","time","overflow","solver_niter")}
        assert all(np.isfinite(a).all() for a in fields.values())
        np.testing.assert_allclose(fields["time"],.64,atol=5e-5,rtol=0)
        assert not np.any(fields["overflow"] & ~np.int64(1024))
        return dict(method=name,ms=wall_ms,hash=fx.digest(fields),
                    time_min=float(fields["time"].min()),time_max=float(fields["time"].max()),
                    warning_end=int(np.count_nonzero(fields["overflow"])))
    warm={k:measure(k) for k in TIMES}
    pairs=[]
    for i in range(blocks):
        assert running()==0
        group=[measure(list(TIMES)[(i+j)%4]) for j in (0,1,3,2)]
        assert running()==0
        assert all(warm[r["method"]]["hash"]==r["hash"] for r in group)
        pairs.append(group)
        print(i,[round(r["ms"],2) for r in group],flush=True)
    durs=[{v["method"]:v["ms"] for v in g} for g in pairs]
    return dict(n=n,schema="rf.timegpu.1",positions=TIMES,source=sha(__file__),
                input_code=sha(ROOT/"tools/rf_gpu.py"),native=fx.XML_SHA,panel=sha(archive),
                inputs=fx.digest(dict(q=q,v=v,f=f,u=u)),solver=sha(solver.__file__),
                device=wp.get_device().name,versions=[mj.__version__,mw.__version__,wp.__version__],
                warm=warm,blocks=pairs,summary={k:dict(median_ms=statistics.median(r[k] for r in durs),
                median_saving_pct=statistics.median(100*(1-r[k]/r["base"]) for r in durs),
                faster=sum(r[k]<r["base"] for r in durs)) for k in TIMES})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worlds",type=int,choices=(512,2048,4096),default=2048)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    assert __debug__ and not a.out.exists()
    sys.path.insert(0,str(ROOT/"scripts"))
    for file in ("go2-inputs.zip","learning-panels.zip"):
        verify_installed(file)
    result=run(a.worlds,8)
    with a.out.open("x") as f:
        json.dump(result,f,indent=1,allow_nan=False)
        f.write("\n")
    print(result["summary"])
