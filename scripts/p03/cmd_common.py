"""P03-dev E09 rigid command suite. No change to E02 or any soft-ground controller."""
from pathlib import Path
import hashlib
import json
import math
import os
import numpy as np

from p02x.resident import ROOT, PLAN, read, head, FLAGS
from p02x.storage import check
from p02x.ladder import sha

ARMS = ('track','recover','mirror','nocue','sync')
SEEDS = (7321,7322,7323)
EVAL = (128,512)
OBS = 45
N = 512
UPDATES = 512
DT = .02
PHASE = DT*2*math.pi*2.4
# Strength limits are physical units. Load is a vertical force applied to
# the trunk COM. It does not change inertia or supply the actor with a label.
SPEC = dict(id='P03-dev-E09', arms=ARMS, seeds=SEEDS, worlds=N, updates=UPDATES, eval=EVAL,
            policy_hz=50, physics_hz=5000, action_steps=100, frame='integrated gyro-z minus commanded yaw',
            inputs=['joint-minus-neutral:12','joint_rate_x0.1:12','gyro_xyz:3','heading_integral:1',
                    'previous_action:12','command_speed:1','command_yaw_rate:1','phase_sin_cos:2','restart_pulse:1'],
            hidden_at_inference=['pose','linear_velocity','contact','load','bias','episode_clock','schedule','seed'],
            train_speed_m_s=[.12,.25], train_turn_rad_s=[.12,.32], train_stop_s=[.50,1.70],
            perturbation='one of nominal, downward trunk COM 2-6 N, abduction command bias +/-4-10 mrad',
            cue='binary during first 160 ms after commanded stop ends, never anticipates release',
            first_truncation='300-599 decisions async; sync arm 600; later all 600. Falls and joint stops reset individually.',
            controls='track includes speed/yaw/heading/lateral. recover adds stop and restart rewards. mirror adds symmetry. nocue and sync modify mirror only.',
            formal=False, **FLAGS)


def check_job(arm,seed):
    check(arm in ARMS and (seed in SEEDS or (seed==7324 and arm=='recover')) and os.environ.get('CODEX_HOOK')=='0'
          and os.getenv('W61_SLOTS'),'unregistered E09 job')
    cfg = read(PLAN/'rigid.json')
    check((cfg['rollout'],cfg['epochs'],cfg['minibatch'],cfg['episode_decisions'])==(32,4,2048,600),'budget')
    return cfg


def save(path, row):
    path = Path(path)
    tmp = path.with_name(path.name+'.partial')
    with tmp.open('w') as f:
        json.dump(row,f,sort_keys=True,allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def digest(*tensors):
    h = hashlib.sha256()
    for a in tensors:
        if not isinstance(a,np.ndarray):
            a = a.detach().cpu().numpy()
        h.update(a.tobytes())
    return h.hexdigest()


def provenance():
    return dict(source=head(), common=sha(Path(__file__)), rigid_sha=sha(PLAN/'rigid.json'),
                gpu=sha(ROOT/'scripts/p02x/gpu.py'))


def net(out):
    import torch
    from torch import nn
    a = nn.Sequential(nn.Linear(OBS,128),nn.ELU(),nn.Linear(128,128),nn.ELU(),nn.Linear(128,out)).cuda()
    nn.init.orthogonal_(a[-1].weight,gain=.01 if out==12 else 1.)
    nn.init.zeros_(a[-1].bias)
    return a


def mirror_indices(device):
    import torch
    # Sagittal reflection changes the sign of abduction and the x,z
    # components of an axial vector. Exchange L/R and advance gait phase by pi.
    swap = [3,4,5,0,1,2,9,10,11,6,7,8]
    idx = swap+[i+12 for i in swap]+list(range(24,28))+[i+28 for i in swap]+list(range(40,45))
    sign = [-1.,1.,1.]*8+[-1.,1.,-1.,-1.]+[-1.,1.,1.]*4+[1.,-1.,-1.,-1.,1.]
    ix = torch.tensor(idx,device=device)
    s = torch.tensor(sign,device=device)
    check(len(idx)==len(sign)==OBS and torch.equal(ix[ix],torch.arange(OBS,device=device))
          and bool((s*s[ix]==1).all()),'invalid mirror')
    return ix,s


def observation(qj,vj,gyro,err,last,cmd,phase,arm):
    import torch
    pulse = cmd[:,2:3]
    if arm=='nocue':
        pulse = torch.zeros_like(pulse)
    return torch.cat((qj,vj*.1,gyro,err[:,None],last,cmd[:,:2],phase.sin()[:,None],phase.cos()[:,None],pulse),1)


def warning_counts(bits):
    # One count per world/decision with the specified bit set anywhere in
    # its 100 physical substeps. Multiple warnings can share a window.
    return dict(linesearch=int(((bits & 1024)!=0).sum()), solver=int(((bits & 512)!=0).sum()),
                other=int(((bits & ~1536)!=0).sum()), any=int((bits!=0).sum()))


class Plant:
    def __init__(self,n,cfg):
        import torch
        from p02x.gpu import inputs,make,XML,wp,mw
        from mujoco_warp._src.types import OverflowType
        check(sha(XML)==cfg['xml_sha256'] and int(OverflowType.LS_ITERATIONS)==1024 and
              int(OverflowType.ITERATIONS)==512,'simulator configuration')
        torch.cuda.set_device(0)
        wp.init()
        wp.set_device('cuda:0')
        torch.cuda.set_stream(wp.stream_to_torch(wp.get_stream()))
        check(wp.get_stream().cuda_stream!=0 and wp.get_stream().cuda_stream==
              torch.cuda.current_stream().cuda_stream,'shared CUDA stream')
        self.initial,_ = inputs()
        m,self.model,self.data,feet,h,prev,reaction,reset = make(n,self.initial)
        self.wp,self.mw = wp,mw
        self.q,self.v,self.u,self.wrench,self.warning = [wp.to_torch(x) for x in
                    (self.data.qpos,self.data.qvel,self.data.ctrl,self.data.xfrc_applied,self.data.overflow)]
        self.body = m.body('trunk').id
        self.n = n
        check(m.opt.timestep==.0002 and np.array_equal(m.jnt_qposadr[m.actuator_trnid[:,0]],np.arange(7,19))
              and np.allclose(m.actuator_gainprm[:,0],60) and np.allclose(m.actuator_biasprm[:,2],-5)
              and self.wrench.shape==(n,m.nbody,6) and self.warning.numel()==n,'Go2 or simulator drift')
        self.warning = self.warning.reshape(n)
        def ten(arr):
            return torch.as_tensor(arr,dtype=torch.float32,device='cuda')
        self.q0,self.v0 = ten(self.initial[:19]),ten(self.initial[19:])
        self.neutral = self.q0[7:]
        self.lo,self.hi = ten(m.actuator_ctrlrange.T)
        self.jlo,self.jhi = ten(m.jnt_range[m.actuator_trnid[:,0]].T)
        self.scale = ten(cfg['action_scale'])
        mw.step(self.model,self.data)
        wp.synchronize()
        with wp.ScopedCapture() as cap:
            for _ in range(10):
                mw.step(self.model,self.data)
        self.graph = cap.graph
        reset()
        self.mask_wp = wp.zeros(n,dtype=wp.bool)
        self.mask = wp.to_torch(self.mask_wp)
        mw.reset_data(self.model,self.data,self.mask_wp)
        wp.synchronize()
        check(torch.equal(self.q,self.q0.expand(n,-1)) and torch.equal(self.v,self.v0.expand(n,-1)),'reset state')
        self.warning.zero_()

    def reset(self,done):
        self.mask.copy_(done)
        self.mw.reset_data(self.model,self.data,self.mask_wp)
        self.q[done] = self.q0
        self.v[done] = self.v0
        self.wrench[done] = 0.

    def step(self,action,bias,down):
        import torch
        nominal = self.neutral+self.scale*action
        nominal[:,::3] += bias[:,None]
        self.u.copy_(nominal.clamp(self.lo,self.hi))
        self.wrench[:,self.body,2] = -down
        self.warning.zero_()
        for _ in range(10):
            self.wp.capture_launch(self.graph)
        upright = 1.-2*(self.q[:,4].square()+self.q[:,5].square())
        fall = (self.q[:,2]<.12)|(upright<.36)
        bad = ((self.q[:,7:]<self.jlo)|(self.q[:,7:]>self.jhi)).any(1)
        invalid = ~torch.isfinite(self.q).all(1)|~torch.isfinite(self.v).all(1)
        return upright,fall,bad,invalid,self.warning.clone()


def draw(world_id,episode,seed):
    """Counter-based sampling. A given world and episode match across arms.

    Paired neighboring worlds see reflected commands and phase, with their
    own simulator histories, independent policy noise and independent resets.
    """
    import torch
    pair = world_id//2
    x = ((episode*N+pair)[:,None]*17+torch.arange(12,device=world_id.device)[None]+seed*8191)
    # Integer hash with wrap after each product, identical for a given tuple.
    x = (x ^ (x>>16))*0x45d9f3b & 0xffffffff
    x = (x ^ (x>>16))*0x45d9f3b & 0xffffffff
    u = ((x ^ (x>>16)) & 0xffffff).float()/(1<<24)
    sign = 1.-2.*(world_id%2).float()
    side = sign*(1.-2.*(u[:,0]<.5).float())
    speed = .12+.13*u[:,1]
    speed2 = .12+.13*u[:,2]
    turn = side*(.12+.2*u[:,3])
    stop = (150+110*u[:,4]).long()
    restart = stop+25+(61*u[:,5]).long()
    mode = (3*u[:,6]).long()
    down = (mode==1).float()*(2+4*u[:,7])
    bias = (mode==2).float()*sign*(.004+.006*u[:,8])*(1.-2.*(u[:,9]<.5).float())
    phase = math.pi*(2*u[:,10]+(sign<0).float())
    first_limit = (300+300*u[:,11]).long()
    return torch.stack((speed,speed2,turn,stop,restart,down,bias,phase,first_limit),1)


def command(schedule,t):
    import torch
    speed,speed2,turn,start,end = schedule[:,:5].unbind(1)
    hold = (t>=start)&(t<end)
    speed_now = torch.where(hold,0.,torch.where(t<end,speed2.where(t>=100,speed),speed))
    omega = torch.where((t>=60)&(t<start),turn,torch.where((t>=end+30)&(t<end+145),-turn,0.))
    cue = ((t>=end)&(t<end+8)).float()
    return torch.stack((speed_now,omega,cue),1)
