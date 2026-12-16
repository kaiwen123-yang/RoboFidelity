"""4.1.0 micro timing only. Local replay of matched controls. No PPO."""
import os,json,hashlib,time,statistics as st,fcntl,gc
from pathlib import Path
import warp as wp
import mujoco as mj
import mujoco_warp as mw
import numpy as np
from p08 import v3_solver_test as fx
base=Path(os.environ.get('RF_FIXTURE_ROOT', Path(__file__).resolve().parents[2]/'assets'/'go2')).resolve()
assert base.is_dir() and 'microsoft' in os.uname().release.lower()
lock=(base/'local-5080.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
wp.config.kernel_cache_dir=os.environ['WARP_CACHE_PATH']
wp.config.log_level=wp.LOG_WARNING
wp.init();wp.set_device("cuda:0")
assert '5080' in wp.get_device().name
assert (mw.__version__,mj.__version__,wp.__version__)==('4.1.0','4.0.0','1.20.0')
model,x=fx.fixture_data(base,mj)
# Within each four-block group each mode appears at each run position once.
order=[[0,2,7,3],[2,3,0,7],[3,7,2,0],[7,0,3,2]]
order+=list(reversed(order))
def time_width(n):
    ids=np.tile(np.arange(512)%6,n//512)
    q,v=[wp.array(x[k][ids].copy(),dtype=float) for k in ['q','v']]
    u=[wp.array(np.tile(ctrl,(n,1)),dtype=float) for ctrl in x['u']]
    models={}
    for flag in order[0]:
        m=mw.put_model(model);m.opt.deterministic=flag;m.opt.tolerance.fill_(float(model.opt.tolerance))
        d=mw.make_data(model,nworld=n,nconmax=32,njmax=160)
        mw.reset_data(m,d);wp.copy(d.qpos,q);wp.copy(d.qvel,v);wp.copy(d.ctrl,u[0])
        for _ in range(2):mw.step(m,d)
        wp.synchronize()
        with wp.ScopedCapture() as ctx:
            for _ in range(10):mw.step(m,d)
        models[flag]=m,d,ctx.graph
    def measure(flag):
        m,d,graph=models[flag]
        mw.reset_data(m,d);wp.copy(d.qpos,q);wp.copy(d.qvel,v)
        wp.synchronize()
        t=time.perf_counter_ns()
        for cmd in u:
            wp.copy(d.ctrl,cmd);wp.capture_launch(graph)
        wp.synchronize()
        delay=(time.perf_counter_ns()-t)*1.e-6
        assert not d.overflow.numpy().any()
        fields={k:getattr(d,k).numpy() for k in ('qpos','qvel','qacc','qfrc_constraint','qacc_warmstart','nefc','solver_niter')}
        assert all(np.isfinite(z).all() for z in fields.values())
        return dict(flag=flag,ms=delay,endpoint=fx.digest(fields))
    warm=[measure(f) for f in order[0]]
    blocks=[[measure(f) for f in seq] for seq in order]
    b=[{v['flag']:v['ms'] for v in row}for row in blocks]
    return dict(warmup=warm,blocks=blocks,median_ms={f:st.median(r[f]for r in b)for f in b[0]},
        ratio_7_over_2=[r[7]/r[2] for r in b],ratio_2_over_0=[r[2]/r[0] for r in b])
data=dict(scope='WSL 5080 Laptop, 210 substeps in 21 graph launches, balanced, eight blocks',
          fixture=fx.digest(x),results={})
for n in [512,2048,4096]:
    data['results'][n]=time_width(n)
    print(n,data['results'][n]['median_ms'],flush=True)
    gc.collect()
Path('paired_timing.json').write_text(json.dumps(data,indent=1,allow_nan=False)+'\n')
