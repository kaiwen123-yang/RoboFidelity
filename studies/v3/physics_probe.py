"""Local open-loop probe. Run from this directory, never on a training host.
Pinned v3_solver_test.fixture_data supplies six initial states and 21 commands.
Use a fresh Python process for each method. No writes outside this folder except
the separate local Warp compilation cache. See report for invocation.
"""
import os, sys, json, time, hashlib, gc, statistics as st
from pathlib import Path
from contextlib import ExitStack
import numpy as np
import mujoco as mj
import mujoco_warp as mw
import warp as wp
from p08 import v3_solver_test as fx

base=Path(os.environ.get('RF_FIXTURE_ROOT', Path(__file__).resolve().parents[2]/'assets'/'go2')).resolve()
assert base.is_dir() and 'microsoft' in os.uname().release.lower()
assert os.environ['CODEX_HOOK']=='0' and os.environ['W61_SLOTS']=='local-dev-5080'
mode=sys.argv[1]
assert mode in ('default','all','v3','rows','cone','atomic','both','constraints','contacts')
assert mode not in ('v3','rows','cone') or mw.__version__=='4.0.0'
W=int(sys.argv[2]) if len(sys.argv)>2 else 512
widths=[int(i) for i in sys.argv[3:]] or [1,4,8]
assert widths[0]==1 and W>=6
wp.config.quiet=True
wp.config.kernel_cache_dir=os.environ['WARP_CACHE_PATH']
wp.init()
wp.set_device("cuda:0")
dev=wp.get_device()
model,x=fx.fixture_data(base,mj)
assert mj.__version__=='4.0.0' and wp.__version__=='1.20.0'
fields=['qpos','qvel','qacc','qacc_warmstart','qfrc_constraint','nefc','solver_niter']
T=fx.STEPS
def hasharr(a):
    return hashlib.sha256(a.tobytes()).hexdigest()
def reference():
    out=[]
    for j in range(6):
        d=mj.MjData(model)
        assert d.qpos.dtype==np.float64
        d.qpos[:]=x['q'][j]
        d.qvel[:]=x['v'][j]
        a=[]
        for t in range(T):
            d.ctrl[:]=x['u'][t//10]
            mj.mj_step(model,d)
            a.append(np.r_[d.qpos,d.qvel,d.qacc,d.qacc_warmstart,d.qfrc_constraint,d.nefc,d.solver_niter[0]])
        assert not sum(w.number for w in d.warning)
        out.append(a)
    return np.array(out).transpose(1,0,2).copy()
cpu=reference()
def errors(A):
    a=A[:,:6].astype('f8')
    vals={}
    for k,e in {
        'trunk_mm':1000*np.linalg.norm(a[:,:,:3]-cpu[:,:,:3],axis=-1),
        'joint_rad':np.abs(a[:,:,7:19]-cpu[:,:,7:19]),
        'linear_mps':np.linalg.norm(a[:,:,19:22]-cpu[:,:,19:22],axis=-1),
        'base_qfrc_N':np.linalg.norm(a[:,:,73:76]-cpu[:,:,73:76],axis=-1),
        'base_net_impulse_Ns':np.linalg.norm((a[:,:,73:76]-cpu[:,:,73:76]).sum(0)*.0002,axis=-1)
    }.items():
        vals[k]=[float(np.median(e)),float(np.quantile(e,.95)),float(e.max())]
    vals['nefc_mismatch']=int((a[:,:,-2]!=cpu[:,:,-2]).sum())
    return vals
def compare(a,b):
    out={}
    for k,left,right in zip(fields+['all'],[0,19,37,55,73,91,92,0],[19,37,55,73,91,92,93,93]):
        aa=a[:,:,left:right]; bb=b[:,:,left:right]
        neq=(aa.view('u4')!=bb.view('u4')).any(-1)
        ticks=np.flatnonzero(neq.any(1))
        out[k]=[int(ticks[0]+1) if len(ticks) else None,int(neq.any(0).sum()),int(neq.sum()),float(np.abs(aa-bb).max())]
    return out
def run_width(scale,reference_trace):
    n=scale*W
    m=mw.put_model(model)
    m.opt.tolerance.fill_(float(model.opt.tolerance))
    if mode=='all':m.opt.deterministic=mw.DeterminismType.ALL
    if mode=='atomic':m.opt.deterministic=mw.DeterminismType.ATOMICS
    stock_flags={'all':7,'atomic':4,'both':3,'constraints':2,'contacts':1}
    if mode in ('both','constraints','contacts'):m.opt.deterministic=stock_flags[mode]
    assert int(m.opt.deterministic)==stock_flags.get(mode,0)
    d=mw.make_data(model,nworld=n,nconmax=32,njmax=160)
    assert not m.is_sparse and m.nv==18
    controls=[wp.array(np.tile(u,(n,1)),dtype=wp.float32) for u in x['u']]
    block=np.arange(W)%6
    def setup(kind,slot):
        first=slot*W
        ids=np.tile(block,scale)
        q=x['q'][ids].copy()
        v=x['v'][ids].copy()
        other=np.ones(n,bool);other[first:first+W]=False
        if kind!='clone':
            q[other,2]+=.12 if kind=='flight' else -.012
            v[other,2]=-.35
        mw.reset_data(m,d)
        d.qpos.assign(q);d.qvel.assign(v)
        wp.copy(d.ctrl,controls[0])
        assert np.array_equal(d.qpos.numpy()[first:first+W],x['q'][block])
        assert np.array_equal(d.qvel.numpy()[first:first+W],x['v'][block])
        assert not d.qacc_warmstart.numpy().any()
        return other
    setup('clone',0)
    for _ in range(3):mw.step(m,d)
    wp.synchronize()
    with wp.ScopedCapture() as cap:mw.step(m,d)
    cases=[('clone',0,False),('clone',0,False)]
    if scale>1:cases += [('dense',0,False),('dense',scale-1,False),('flight',0,False),('dense',0,True)]
    runs=[]; anchor=None
    for case,(kind,slot,reset) in enumerate(cases):
        other=setup(kind,slot)
        mask=other & ((np.arange(n)%3)==1)
        reset_mask=wp.array(mask,dtype=wp.bool)
        start=slot*W
        seq=[];pool=[];hits=[];warnings=0
        for t in range(T):
            if reset and t in (37,109,167):mw.reset_data(m,d,reset_mask)
            if t%10==0 or (reset and t in (37,109,167)):wp.copy(d.ctrl,controls[t//10])
            wp.capture_launch(cap.graph)
            obs=[getattr(d,k).numpy().reshape(n,-1) for k in fields]
            values=np.concatenate([a[start:start+W].astype('f4',copy=False) for a in obs],axis=1)
            assert values.shape==(W,93) and np.isfinite(values).all()
            seq.append(values)
            pool.append(int(d.nacon.numpy()[0]))
            assert 0<=pool[-1]<=d.naconmax and not d.overflow.numpy().any()
            hits.append(float(obs[-2][other].mean()) if other.any() else 0.)
            if hasattr(d,'warning'):warnings+=1
        trace=np.stack(seq)
        if anchor is None:anchor=trace
        if reference_trace is None:reference_trace=trace
        row=dict(case=case,peers=kind,slot=slot,reset_worlds=int(mask.sum()) if reset else 0,
                 trace=hasharr(trace),within=compare(anchor,trace),solo=compare(reference_trace,trace),
                 cpu6=errors(trace),pool_peak=max(pool),pool_mean=st.mean(pool),peer_nefc=st.mean(hits),
                 warning_attr_samples=warnings,max_niter=int(trace[:,:,-1].max()))
        runs.append(row)
        print(n,case,kind,slot,'solo',row['solo']['all'],'local',row['within']['all'],flush=True)
    # Matched micro-timing. No telemetry, resets or readbacks inside these windows.
    times=[]
    for _ in range(6):
        setup('clone',0)
        wp.synchronize()
        t0=time.perf_counter()
        for u in controls:
            wp.copy(d.ctrl,u)
            for _ in range(10):wp.capture_launch(cap.graph)
        wp.synchronize()
        times.append(time.perf_counter()-t0)
    return dict(nworld=n,first_excluded_s=times[0],times_s=times[1:],
                median_s=st.median(times[1:]),naconmax=d.naconmax,rows=runs),reference_trace
with ExitStack() as ctx:
    if mode in ('v3','rows','cone'):
        from p08 import v3_order,v3_reduce
        ctx.enter_context(v3_order.setting())
        ctx.enter_context(v3_reduce.setting(cone=mode!='rows',grad=mode=='v3'))
    result=dict(method=mode,mj=mj.__version__,mjwarp=mw.__version__,warp=wp.__version__,
                gpu=dev.name,xml=fx.XML_SHA,inputs=fx.digest(x),cpu_sha=hasharr(cpu),steps=T,
                reference='native MuJoCo C float64, warm initial zero, six worlds',width=W,
                columns=['first_tick_1based','affected_worlds','different_world_ticks','max_absolute'],
                cpu_columns=['median','p95','max'],groups=[])
    ref=None
    for scale in widths:
        g,ref=run_width(scale,ref)
        result['groups'].append(g)
        gc.collect()
    path=Path(f'probe-{mw.__version__}-{mode}-{W}.json')
    path.write_text(json.dumps(result,ensure_ascii=False,indent=1,allow_nan=False)+'\n',encoding='utf8')
    print(path,[round(z['median_s'],5) for z in result['groups']])
