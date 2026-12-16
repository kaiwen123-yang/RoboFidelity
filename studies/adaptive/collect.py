"""CPU-only frozen-policy counterfactual. Local WSL fixture, no training or remote calls."""
from pathlib import Path
import hashlib,json,math,os,time,sys
import numpy as np
import torch
from torch import nn
import mujoco as mj
from p08 import v3_solver_test as fx
from p06.train import draw,command
from p06.support import Evidence
from p07.objectives import Rewards
from p03.cmd_common import PHASE,observation
from p03.e11_signal import TH
base=Path(os.environ.get('RF_FIXTURE_ROOT', Path(__file__).resolve().parents[2]/'assets'/'go2')).resolve()
if os.getenv('CUDA_VISIBLE_DEVICES')!='-1' or mj.__version__!='4.0.0':
    raise RuntimeError('CPU replay needs CUDA_VISIBLE_DEVICES=-1 and MuJoCo Core 4.0.0')
if not base.is_dir():
    raise FileNotFoundError('See docs/reproduce.md for RF_FIXTURE_ROOT')
torch.set_num_threads(1)
mode=os.environ.get('PROBE_POLICY','coupled')
ck=base/'review2'/(mode+'.pt')
if hashlib.sha256(ck.read_bytes()).hexdigest()!={'coupled':'4eee09d183298b89e9e1b0068e19bbb6e7c44fe2e7aaad146e7706684fb6bd78','peak':'2fc29f0b93d88a031514fbee7531c829f3b7e0ebf81f0dcd529f7432a7addd0f'}[mode]:
    raise ValueError('unverified 8011 checkpoint')
def nets():
    cp=torch.load(ck,map_location='cpu',weights_only=True)
    assert cp['seed']==8011 and cp['update']==512 and cp['protocol']['P08_treatment']==mode
    def net(name,n):
        k=nn.Sequential(nn.Linear(45,128),nn.ELU(),nn.Linear(128,128),nn.ELU(),nn.Linear(128,n))
        k.load_state_dict(cp[name])
        return k.eval()
    aux=nn.Sequential(nn.Linear(140,96),nn.ELU(),nn.Linear(96,6))
    aux.load_state_dict(cp['aux'])
    return net('actor',12),net('critic',1),aux.eval(),cp['logstd']

def fresh():
    m,_=fx.fixture_data(base,mj)
    with np.load(base/fx.TRAJECTORY,allow_pickle=False) as f:
        x=f['control'][0,1:38].copy().astype('f4')
    return m,x

def force(m,d,feet):
    z=np.zeros(4);out=np.zeros(6)
    for j,c in enumerate(d.contact):
        a,b=int(c.geom1),int(c.geom2)
        if a not in feet and b not in feet:continue
        mj.mj_contactForce(m,d,j,out)
        z[feet[b if b in feet else a]]+=(out[:3]@c.frame.reshape(3,3))[2]*(1 if b in feet else -1)
    return z

def predict_inputs(m,pre,feet):
    # Only q and v at the start of an action. Separate kinematic workspace.
    mj.mj_kinematics(m,pre);mj.mj_comPos(m,pre);mj.mj_camlight(m,pre)
    mj.mj_fwdPosition(m,pre)
    jac=np.empty((3,m.nv));r=[]
    for fid in feet:
        mj.mj_jacGeom(m,pre,jac,None,fid)
        r.append([pre.geom_xpos[fid,2]-m.geom_size[fid,0],jac[2]@pre.qvel])
    return np.array(r)

@torch.no_grad()
def main(path):
    t0=time.monotonic()
    actor,critic,aux,ls=nets()
    models={k:fresh()[0]for k in ['H','L','F']}
    m,initial=fresh()
    models['L'].opt.timestep=.0004; models['F'].opt.timestep=.0001
    aligned='aligned' in sys.argv
    if 'finer' in sys.argv:
        models['Q']=fresh()[0];models['Q'].opt.timestep=.00005
    scratch={k:mj.MjData(v) for k,v in models.items()}
    feet={m.geom(n).id:i for i,n in enumerate(('FL','FR','RL','RR'))}
    skeleton=mj.MjData(m)
    n=32;T=320
    ids=torch.arange(0,2*n,2);plan=draw(ids,torch.zeros_like(ids),17439 if mode=='coupled' else 19631)
    g=torch.Generator().manual_seed(5612026 if mode=='coupled' else 5612027)
    noise=torch.randn((T,n,12),generator=g)
    ds={k:[mj.MjData(model) for _ in range(n)] for k,model in models.items()}
    for d in ds['H']:d.qpos[:]=initial[:19];d.qvel[:]=initial[19:]
    scale=torch.tensor([.18,.32,.4]*4)
    q0=torch.tensor(initial[:19]);lo,hi=torch.tensor(m.actuator_ctrlrange.T,dtype=torch.float32)
    jl,jh=torch.tensor(m.jnt_range[m.actuator_trnid[:,0]].T,dtype=torch.float32)
    phase=plan[:,7].clone();gyroerr=torch.zeros(n);heading=torch.zeros(n);last=torch.zeros(n,12)
    ref=q0[:2].expand(n,2).clone()
    prev=torch.tensor(initial[22:25]).expand(n,3).clone()
    q=q0.expand(n,19);v=torch.tensor(initial[19:]).expand(n,18)
    history=Evidence(n,'cpu'); shaping=Rewards(n,'cpu')
    spec=int(mj.mjtState.mjSTATE_INTEGRATION)
    ss=np.empty((n,mj.mj_stateSize(m,spec)))
    saved={}
    def add(k,*arrays):
        for a in arrays:
            x=a.detach().numpy() if isinstance(a,torch.Tensor) else np.asarray(a)
            saved.setdefault(k,[]).append(x.copy())
    for t in range(T):
        cmd=command(plan,torch.full((n,),t,dtype=torch.long))
        nx=command(plan,torch.full((n,),t+1,dtype=torch.long))
        obs=observation(q[:,7:]-q0[7:],v[:,6:],.5*(v[:,3:6]+prev),gyroerr,last,cmd,phase,'track')
        mu=actor(obs); raw=mu+noise[t]*ls.exp();act=raw.tanh()
        ctrl=q0[7:]+act*scale;ctrl[:,::3]+=plan[:,6,None];ctrl=ctrl.clamp(lo,hi)
        speed,omega,cue=cmd.unbind(1);stopped=speed==0
        add('obs',obs);add('raw',raw);add('old',critic(obs).flatten())
        add('stop',stopped);add('cue',cue);add('prev_force',history.hist[-1])
        add('hist_min',history.hist.amin(0));add('hist_mean',history.hist.mean(0));add('last_sign',history.last)
        add('held',shaping.held);add('speed0',v[:,:2].norm(dim=1))
        kin=[]
        for j,d in enumerate(ds['H']):
            d.ctrl[:]=ctrl[j].numpy();d.xfrc_applied[m.body('trunk').id,2]=-float(plan[j,5])
            mj.mj_getState(m,d,ss[j],spec)
            skeleton.qpos[:]=d.qpos;skeleton.qvel[:]=d.qvel
            kin.append(predict_inputs(m,skeleton,feet))
        add('kin',np.array(kin))
        heading+=.02*omega;c,s=heading.cos(),heading.sin()
        ref+=.02*torch.stack([speed*c,speed*s],1)
        phasen=phase+PHASE
        previous=v[:,3:6].clone()
        hs,sg,held=history.hist.clone(),history.last.clone(),shaping.held.clone()
        for k in [key for key in models if key!='H']+['H']:
            model=models[k]
            sub=round(.002/model.opt.timestep)
            assert abs(sub*model.opt.timestep-.002)<1e-12
            forces=np.empty((10,n,4),'f4');xy=np.empty((10,n,2),'f4')
            iter_last=np.empty((10,n),int)
            for j,d in enumerate(ds[k]):
                if k!='H':mj.mj_setState(model,d,ss[j],spec)
                for u in range(10):
                    mj.mj_step(model,d,nstep=sub)
                    xy[u,j]=d.qvel[:2]
                    if aligned:
                        state=scratch[k]
                        buf=np.empty(ss.shape[1])
                        mj.mj_getState(model,d,buf,spec)
                        mj.mj_setState(model,state,buf,spec)
                        mj.mj_forward(model,state)
                        forces[u,j]=force(model,state,feet)
                    else:forces[u,j]=force(model,d,feet)
                    iter_last[u,j]=d.solver_niter[0]
            nq=torch.tensor(np.stack([d.qpos for d in ds[k]]),dtype=torch.float32)
            nv=torch.tensor(np.stack([d.qvel for d in ds[k]]),dtype=torch.float32)
            assert torch.isfinite(nq).all() and torch.isfinite(nv).all()
            up=1.-2*(nq[:,4].square()+nq[:,5].square())
            terminal=(nq[:,2]<.12)|(up<.36)|((nq[:,7:]<jl)|(nq[:,7:]>jh)).any(1)
            err=((c*nv[:,0]+s*nv[:,1])-speed).abs()
            lat=-s*nv[:,0]+c*nv[:,1]
            delta=nq[:,:2]-ref;cross=-s*delta[:,0]+c*delta[:,1]
            w,x,y,z=nq[:,3:7].unbind(1)
            yaw=torch.atan2(2*(w*z+x*y),1.-2*(y*y+z*z))
            reward=(1.8*torch.exp(-24*err.square())+.60*up+.52*torch.exp(-6*(nv[:,5]-omega).square())
                -.55*(1.-torch.exp(-42*lat.square()))-.30*(1.-torch.exp(-10*cross.square()))
                -.35*(1.-torch.exp(-8*(yaw-heading).square()))-.25*lat.square()
                -.02*nv[:,3:5].square().sum(1)-20*(nq[:,2]-.29).square()
                -.008*(last-act).square().sum(1)-.0003*nv[:,6:].square().sum(1)-5.*terminal.float())
            history.hist.copy_(hs);history.last.copy_(sg);shaping.held.copy_(held)
            lab,quality,swap,supp=history.read(torch.from_numpy(forces),~stopped)
            bonus,locked=shaping.compute(stopped,torch.from_numpy(xy),swap,terminal)
            if mode=='peak':
                sq=torch.from_numpy(xy).square().sum(-1)
                bonus+=.35*(torch.exp(-160*sq.amax(0))-torch.exp(-160*sq.mean(0)))*stopped*(~terminal)
            reward+=bonus
            gyron=gyroerr+.02*(nv[:,5]-omega)
            xnext=observation(nq[:,7:]-q0[7:],nv[:,6:],.5*(nv[:,3:6]+previous),gyron,act,nx,phasen,'track')
            boot=critic(xnext).flatten()
            for f,val in [('q',nq),('v',nv),('lab',lab),('sw',swap),('lk',locked),('term',terminal),('r',reward),
                    ('boot',boot),('iter',iter_last.max(0)),('force',forces.transpose(1,0,2))]:add(k+f,val)
            if k=='H':q,v,gyroerr,prev,last,phase=nq,nv,gyron,previous,act,phasen
        if t%64==63:print('step',t+1,'elapsed',round(time.monotonic()-t0,2),'H terminal',np.sum(saved['Hterm']),flush=True)
    for k in models:
        assert not sum(w.number for w in scratch[k].warning)
        assert sum(sum(w.number for w in d.warning) for d in ds[k])==0
        print(k,'terminal',np.sum(saved[k+'term']),'swap',np.sum(saved[k+'sw']),'locked',np.sum(saved[k+'lk']))
    np.savez(path,**{k:np.stack(x) for k,x in saved.items()},ids=ids.numpy(),plan=plan.numpy(),ls=ls.numpy())
    print('input bytes',Path(path).stat().st_size,'wall',time.monotonic()-t0,flush=True)

if __name__=='__main__':main(sys.argv[1])
