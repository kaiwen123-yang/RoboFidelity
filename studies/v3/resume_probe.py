"""Independent C/FP64 control. No GPU, training process or checkpoint writes."""
import os,json,hashlib
from pathlib import Path
import numpy as np
import mujoco as mj
from p08 import v3_solver_test as fx
assert os.environ.get("CUDA_VISIBLE_DEVICES")=="-1" and mj.__version__=='4.0.0'
assets=Path(os.environ.get('RF_FIXTURE_ROOT', Path(__file__).resolve().parents[2]/'assets'/'go2')).resolve()
import importlib.util
hxml=Path(importlib.util.find_spec('mujoco_warp').origin).parent/'test_data/humanoid/humanoid.xml'
assert hashlib.sha256(hxml.read_bytes()).hexdigest()=='0a85cb5b1d86bbae5fab9ed8a5a5657c697600674f421293a15aea6754928adf'
go,g=fx.fixture_data(assets,mj)
hu=mj.MjModel.from_xml_path(str(hxml))
full=int(mj.mjtState.mjSTATE_INTEGRATION)
def state(m,d):
    a=np.empty(mj.mj_stateSize(m,full))
    mj.mj_getState(m,d,a,full)
    return a
def copy(m,d,cold):
    a=state(m,d)
    c=mj.MjData(m)
    mj.mj_setState(m,c,a,full)
    assert state(m,c).tobytes()==a.tobytes()
    if cold:c.qacc_warmstart[:]=0
    return c
def run(name,m,n):
    data=[]
    for world in range(6):
        d=mj.MjData(m)
        if name=='Go2':
            d.qpos[:]=g['q'][world]
            d.qvel[:]=g['v'][world]
        else:
            if world%3:mj.mj_resetDataKeyframe(m,d,world%3-1)
            if world>=3:d.qpos[2]+=.025;d.qvel[0]+=.15
        assert d.qpos.dtype==np.float64
        for t in range(n):
            if name=='Go2':d.ctrl[:]=g['u'][t//10]
            else:d.ctrl[:]=.03*np.sin(.09*t+np.arange(m.nu)*.3)
            if t in (1,10,31,64,100,150):
                c=copy(m,d,False)
                b=copy(m,d,True)
                a=dict(world=world,cut=t,first_qv_diff=None,different_contact_count_steps=0,
                      warm_norm=float(np.linalg.norm(d.qacc_warmstart)),max_position_m=0.,max_qv_abs=0.,
                      first_step_max_qvel=0.,first_step_base_force_N=0.,first_step_ncon=None,
                      different_solver_iterations=0,steps=0,full_state_replay_exact=True)
                data.append(a)
            mj.mj_step(m,d)
            if t==0:continue
            for e in (c,b):
                e.ctrl[:]=d.ctrl
                mj.mj_step(m,e)
            assert state(m,d).tobytes()==state(m,c).tobytes()
            assert np.isfinite(state(m,b)).all() and np.isfinite(state(m,d)).all()
            assert all(not sum(i.number for i in x.warning) for x in [d,c,b])
            qdiff=np.abs(d.qpos-b.qpos)
            vdiff=np.abs(d.qvel-b.qvel)
            a['steps']+=1
            if t==a['cut']:
                a['first_step_ncon']=d.ncon
                a['first_step_max_qvel']=float(vdiff.max())
                a['first_step_base_force_N']=float(np.linalg.norm(d.qfrc_constraint[:3]-b.qfrc_constraint[:3]))
            if a['first_qv_diff'] is None and (d.qpos.tobytes()!=b.qpos.tobytes() or d.qvel.tobytes()!=b.qvel.tobytes()):
                a['first_qv_diff']=t+1-a['cut']
            a['max_position_m']=max(a['max_position_m'],float(np.linalg.norm(qdiff[:3])))
            a['max_qv_abs']=max(a['max_qv_abs'],float(max(qdiff.max(),vdiff.max())))
            a['different_contact_count_steps']+=int(d.ncon!=b.ncon)
            a['different_solver_iterations']+=int(not np.array_equal(d.solver_niter,b.solver_niter))
    return dict(nv=m.nv,timestep=m.opt.timestep,intervals=len(data),steps=sum(r['steps'] for r in data),
      failed_no_warmstart=sum(r['first_qv_diff'] is not None for r in data),
      failed_first_step=sum(r['first_qv_diff']==1 for r in data),
      different_iterations=sum(r['different_solver_iterations']>0 for r in data),
      different_contacts=sum(r['different_contact_count_steps']>0 for r in data),
      max_position_m=max(r['max_position_m']for r in data),
      max_first_qvel=max(r['first_step_max_qvel']for r in data),
      max_first_force_N=max(r['first_step_base_force_N']for r in data),data=data)
out={name:run(name,m,210)for name,m in [('Go2',go),('Humanoid',hu)]}
for name,row in out.items():print(name,{k:v for k,v in row.items() if k!='data'})
Path('cpu_resume.json').write_text(json.dumps(out,indent=1,allow_nan=False)+'\n')
