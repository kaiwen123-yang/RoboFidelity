"""E11: interventions on actor output, unchanged 50 Hz commands and native dynamics."""
import os,sys,time,types,json
from pathlib import Path
import numpy as np
from p03.factor_eval import legacy,TRAIN,load_policy,net,check_job,check,sha,read,save,OUT,job,REV,analyze
from p03.cmd_bandwidth import Recorder
from p03.cmd_common import Plant
ARMS=('identity','mean2','delay10','slew','mean3','delay20')
DESIGN=dict(identity='Original unfiltered actor target. Same original action and 100 physics steps.',
    mean2='0.5(raw t + raw t-1); delay at low frequency 10ms. Nyquist zero.',
    delay10='50 native steps with previous raw target followed by 50 with current raw target. Pure delay, no averaging.',
    slew='Bound each scaled joint reference increment to 0.08 rad per 20ms, before the existing physical clamp.',
    mean3='0.25(raw t + raw t-2) + 0.5 raw t-1. Low frequency delay 20ms. Nyquist zero.',
    delay20='Pure one decision delay. No filtering.',
    convention='Fixed actor, public command and same observation cadence. Previous action channel receives the actor output, identical to training. Interventions at actuator interface, after policy output. Computation uses normalized action with actual actuator scaling. Prehistory neutral in all arms; same bias and downward force. No changes to hard limits.',
    evaluation='384 matched cases, 600 decisions each, no training. Retain first fall/limit/nonfinite failure and exclude later signals. Same-order commands only, fresh plant per arm. Independent numerical realizations, no trajectory equality assumption.')
def key(arm):return job('E11-'+arm+'-7321-512')
class Sensor(Recorder):
    def __init__(self,sim,arm):
        import torch
        super().__init__(sim)
        self.arm=arm
        self.torque=self.wp.to_torch(sim.data.actuator_force)
        check(self.torque.shape==(384,12),'actuator order')
        self.sample['torque']=torch.empty_like(self.sample['ctrl'])
        self.requests=torch.empty((600,384,12),device='cuda')
        self.left=torch.zeros((384,12),device='cuda')
        self.right=torch.zeros_like(self.left)
        self.filtered=torch.zeros_like(self.left)
    def capture_launch(self,graph):
        if self.arm=='delay10' and self.count%10==5:self.sim.u.copy_(self.late)
        super().capture_launch(graph)
        self.sample['torque'][self.count-1].copy_(self.torque)
    def transform(self,a,bias):
        import torch
        t=self.count//10
        check(self.count==t*10 and t<600,'policy clock')
        self.requests[t].copy_(a)
        if self.arm=='identity':y=a
        elif self.arm=='mean2':y=.5*(a+self.left)
        elif self.arm=='mean3':y=.25*(a+self.right)+.5*self.left
        elif self.arm=='slew':
            cap=.08/self.sim.scale
            y=self.filtered+(a-self.filtered).clamp(-cap,cap)
        elif self.arm=='delay10':
            target=self.sim.neutral+self.sim.scale*a
            target[:,::3]+=bias[:,None]
            self.late=target.clamp(self.sim.lo,self.sim.hi)
            y=self.left.clone()
        elif self.arm=='delay20':y=self.left.clone()
        self.filtered.copy_(y);self.right.copy_(self.left);self.left.copy_(a)
        return y
    def clear(self,mask):
        self.left[mask]=0.;self.right[mask]=0.;self.filtered[mask]=0.
class Drive(Plant):
    def attach(self,arm):
        self.wp=Sensor(self,arm)
    def step(self,action,bias,down):
        return super().step(self.wp.transform(action,bias),bias,down)
    def reset(self,done):
        super().reset(done)
        if isinstance(self.wp,Sensor):self.wp.clear(done)
def run(arm):
    import torch
    from p02x.rigid_train import qualification
    check(arm in ARMS and os.getenv('W61_SLOTS') and qualification()['passed'],'E11 protocol')
    torch.set_num_threads(1)
    cfg=check_job('track',7321)
    weights,m=load_policy('E09','track',7321,512)
    old=TRAIN/'work/p03/P03-dev-E09eval-track-7321-512'
    ref=read(old/'summary.json')
    check(m['checkpoint']==ref['checkpoint'] and sha(old/'commands.npz')==ref['panels']['commands']['artifact_sha256'],'frozen control')
    out=OUT/key(arm)
    out.mkdir(exist_ok=False)
    m.update(id=out.name,method=arm,design=DESIGN,actor_sha=m['checkpoint'],original=sha(old/'summary.json'),pid=os.getpid())
    save(out/'issued.json',m)
    sim=Drive(384,cfg)
    actor=net(12);actor.load_state_dict(weights['actor']);actor.eval()
    sim.attach(arm)
    panel=legacy.run_panel(sim,actor,'track','commands',out)
    check(panel['matrix_sha256']==ref['panels']['commands']['matrix_sha256'],'matrix identity')
    signals=sim.wp.arrays()
    with np.load(out/'commands.npz') as data:
        x=dict(data)
    check(all(np.array_equal(signals[k][9::10],x[a],equal_nan=True) for k,a in
        [('qpos','pose'),('qvel','vel'),('ctrl','ctrl'),('warning','warning')]),'endpoint mismatch')
    u=signals['ctrl'].reshape(600,10,384,12)
    raw=sim.wp.requests.cpu().numpy()
    keep=(np.arange(600)[:,None]<=x['first'][None,:])
    scale=np.asarray(cfg['action_scale'],dtype=np.float32)
    neutral=sim.neutral.cpu().numpy()
    lo,hi=sim.lo.cpu().numpy(),sim.hi.cpu().numpy()
    def command(y):
        c=neutral+scale*y
        c[:,:,::3]+=x['bias'].astype(np.float32)[:,:,None]
        return np.clip(c,lo,hi)
    previous=np.concatenate((np.zeros_like(raw[:1]),raw[:-1]))
    earlier=np.concatenate((np.zeros_like(raw[:2]),raw[:-2]))
    if arm=='slew':
        y=np.zeros_like(raw);prior=np.zeros_like(raw[0])
        for j,a in enumerate(raw):
            prior=prior+np.clip(a-prior,-.08/scale,.08/scale)
            y[j]=prior
    else:y={'mean2':.5*(raw+previous),'mean3':.25*(raw+earlier)+.5*previous,'delay20':previous}.get(arm,raw)
    expected=command(y)
    mismatch=float(np.max(abs(expected[keep]-u[:,9][keep])))
    initial=command(previous) if arm=='delay10' else expected
    first_error=float(np.max(abs(initial[keep]-u[:,0][keep])))
    changes=[int(np.any(u[:,i-1][keep]!=u[:,i][keep],axis=1).sum()) for i in range(1,10)]
    check(max(mismatch,first_error)<3.e-5 and all(v==0 for i,v in enumerate(changes,1) if i!=5 or arm!='delay10'),'controller drift')
    np.savez_compressed(out/'native500.npz',**signals,normalized_actor=raw,dt=.002)
    cases,stats=analyze(x)
    save(out/'summary.json',dict(m,ok=True,requested=384,completed=panel['completed'],metrics=panel,stop=stats,
        ctrl_max_error=[first_error,mismatch],intradecision_changes=changes,physics_steps=panel['physics_steps'],
        total_native_steps=600*384*100,native_sha=sha(out/'native500.npz'),phase='five graphs per 10 ms, measurements every 10 native steps'))
    print(arm,panel['completed'],stats['total']['counts'],changes,flush=True)
if __name__=='__main__':run(sys.argv[1])
