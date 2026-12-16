"""One finite, continuing rigid Go2 PPO baseline. No old E/F ticket, replay or time limit."""
import hashlib,json,os,sys,time
from pathlib import Path
import numpy as np
from .resident import ROOT,DATA,PLAN,read,put,head,FLAGS
from .storage import check,now
from .ladder import sha

def qualification():
    cfg=read(PLAN/'rigid.json')
    old=ROOT.parent/cfg['reference_runtime']/'work/p02x'
    graph=read(old/'graph.json');state=read(old/'state.json')
    check(graph['sha']==cfg['base'] and graph['hash']==cfg['graph']==state['hash'],'R1 graph')
    evidence={}
    for k in ('L6_cpu','L6_single','L6_multi','L6_replay','L6_feedback'):
        r=state['tasks'][k];p=old/(k+'.json')
        check(r['state']=='done' and r['passed'] and sha(p)==r['sha256'],'R1 evidence')
        evidence[k]=read(p)
    v=ROOT.parent/cfg['coupled_path']
    c=read(v/'receipt.json');issue=read(v/'issued.json')
    check(sha(v/'receipt.json')==cfg['coupled_sha256'] and sha(v/'native.npz')==c['native_sha256']
          and sha(v/'warp.npz')==c['gpu_sha256'] and sha(ROOT/'scripts/p02x/gpu.py')==issue['gpu'],'coupled evidence')
    for x in (evidence['L6_replay'],c):
        check(x['passed'] and x['reset_isolated'] and x['physical_s']==2 and x['missing_transitions']==0 and
              x['event_p95_ms']<=10 and x['position_rms_mm']<=10 and x['orientation_rms_deg']<=1 and
              max(x['impulse_relative'])<=.05 and x['command_sha256']==evidence['L6_cpu']['command_sha256'],
              'R1 deviation')
    speed=evidence['L6_feedback']
    check(speed['reset_isolated'] and speed['nonzero_cells']>0 and speed['feedback_steps_s']>=10000 and
          speed['physics_steps']==10*speed['feedback_steps'] and c['joint_limit_ticks']==0 and
          evidence['L6_replay']['violations']==0,'complete feedback')
    return dict(ok=True,passed=True,source_graph=graph['hash'],original_full_R1=read(old/'L6_R1.json')['passed'],
                scope='rigid PPO only, numerical coupling checked, no TM-P or memory-guided training',
                coupled=c,feedback_steps_s=speed['feedback_steps_s'],reference=cfg['coupled_sha256'])

def train(name):
    gate=qualification()
    import torch
    from torch import nn
    from torch.distributions import Normal
    from .gpu import inputs,make,mw,wp,XML
    torch.set_num_threads(1)
    cfg=read(PLAN/'rigid.json');spec=cfg['runs'][name]
    check(os.getenv('W61_SLOTS') and name in cfg['runs'],'registered lease')
    check(sha(XML)==cfg['xml_sha256'],'robot changed')
    base=DATA/'training'/name;base.mkdir(exist_ok=False,parents=True)
    n=spec['worlds'];T=cfg['rollout'];epochs=cfg['epochs'];limit=spec['updates']
    training_root=ROOT.parent/'MCP-RL-p02x-develop/work/p02x/training'
    if name in ('baseline','restore'):
        completed=read(training_root/'integration/receipt.json')
        check(completed['passed'] and completed['update']==24 and completed['total_full']>0
             and completed['checkpoint']['sha256']==cfg['integration_checkpoint'],'integration proof')
    if name=='baseline':
        recovered=read(training_root/'restore/receipt.json')
        check(recovered['passed'] and recovered['restored_from']==cfg['integration_checkpoint'] and
              recovered['actor_delta']>0 and recovered['optimizer_end']>recovered['optimizer_start']>0,
              'independent optimizer restoration')
    torch.manual_seed(spec['seed'])
    torch.cuda.manual_seed_all(spec['seed']);torch.cuda.set_device(0)
    wp.init();wp.set_device('cuda:0')
    # The CUDA default stream has handle zero and cannot be captured by Warp.
    shared=wp.get_stream()
    torch.cuda.set_stream(wp.stream_to_torch(shared))
    initial,u=inputs()
    m,model,d,feet,h,prev,reaction,reset=make(n,initial)
    check(m.opt.timestep==.0002 and np.all(m.jnt_qposadr[m.actuator_trnid[:,0]]==np.arange(7,19))
           and np.allclose(m.actuator_gainprm[:,0],60) and np.allclose(m.actuator_biasprm[:,2],-5),'PD and order')
    device='cuda'
    def tensor(a):return torch.as_tensor(a,device=device,dtype=torch.float32)
    q,v,ctrl=[wp.to_torch(a) for a in (d.qpos,d.qvel,d.ctrl)]
    neutral=tensor(initial[7:19]);lower,upper=tensor(m.actuator_ctrlrange.T)
    lowj,highj=tensor(m.jnt_range[m.actuator_trnid[:,0]].T)
    q0=tensor(initial[:19]);v0=tensor(initial[19:])
    scale=tensor(cfg["action_scale"])
    obs_dim=49
    def network(out):
        net=nn.Sequential(nn.Linear(obs_dim,128),nn.ELU(),nn.Linear(128,128),nn.ELU(),nn.Linear(128,out)).cuda()
        nn.init.orthogonal_(net[-1].weight,gain=.01 if out==12 else 1.)
        nn.init.zeros_(net[-1].bias)
        return net
    actor,critic=network(12),network(1)
    logstd=nn.Parameter(torch.full((12,),-.9,device=device))
    params=[*actor.parameters(),*critic.parameters(),logstd]
    opt=torch.optim.Adam(params,lr=cfg['lr'],eps=1.e-5)
    restored=None
    first_step=0
    if name=='restore':
        path=training_root/'integration'/completed['checkpoint']['name']
        check(sha(path)==cfg['integration_checkpoint'],'source checkpoint')
        old=torch.load(path,weights_only=True,map_location='cpu')
        actor.load_state_dict(old['actor']);critic.load_state_dict(old['critic'])
        logstd.data.copy_(old['logstd']);opt.load_state_dict(old['optimizer'])
        torch.set_rng_state(old['rng']);torch.cuda.set_rng_state(old['cuda_rng'])
        first_step=int(opt.state[params[0]]['step'])
        restored=sha(path)
    start_weights=actor[-1].weight.detach().clone()
    command=torch.empty(n,1,device=device).uniform_(.12,.25)
    phase=torch.rand(n,1,device=device)*6.2831853
    tick=torch.zeros(n,dtype=torch.long,device=device)
    last=torch.zeros(n,12,device=device)
    def observe():
        # Height, body orientation, joint positions, velocities, previous action,
        # requested forward speed and the same phase clock for every policy.
        return torch.cat((q[:,2:7],q[:,7:]-neutral,v[:,:6],v[:,6:]*.1,last,command,phase.sin()),1)
    check(observe().shape[-1]==obs_dim,'observation contract')
    def substep():mw.step(model,d)
    check(wp.get_stream().cuda_stream!=0 and wp.get_stream().cuda_stream==torch.cuda.current_stream().cuda_stream,'capturable shared stream')
    substep();wp.synchronize()
    with wp.ScopedCapture() as cap:
        for _ in range(10):substep()
    graph=cap.graph
    reset();wp.synchronize()
    mujoco_mask=wp.zeros(n,dtype=wp.bool)
    mask=wp.to_torch(mujoco_mask)
    # Reset only selected simulator worlds. Warm graph construction is outside measurement.
    mw.reset_data(model,d,mujoco_mask);wp.synchronize()
    def restart(done):
        mask.copy_(done)
        mw.reset_data(model,d,mujoco_mask)
        q[done]=q0;v[done]=v0
        tick[done]=0;last[done]=0.
        command[done]=torch.empty_like(command).uniform_(.12,.25)[done]
        phase[done]=torch.rand_like(phase)[done]*6.2831853
    def value(o):return critic(o).flatten()
    def policy(o):return Normal(actor(o),logstd.exp(),validate_args=False)
    def save_checkpoint(epoch):
        tmp=base/'pending.pt'
        torch.save(dict(actor=actor.state_dict(),critic=critic.state_dict(),logstd=logstd.detach(),
            optimizer=opt.state_dict(),rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),
            updates=epoch,seed=spec['seed'],source=head(),cfg_sha256=sha(PLAN/'rigid.json'),
            rollout_boundary='new independent environments on restoration',observations=obs_dim),tmp)
        path=base/f'update-{epoch:06d}.pt';tmp.replace(path)
        a=torch.load(path,weights_only=True,map_location='cpu')
        check(a['updates']==epoch and torch.equal(a['actor']['4.weight'],actor[-1].weight.detach().cpu()),'saved actor')
        return dict(name=path.name,sha256=sha(path),bytes=path.stat().st_size)
    started=time.perf_counter()
    spec_id=hashlib.sha256(json.dumps([cfg,name,head()],sort_keys=True).encode()).hexdigest()
    put(base/'start.json',dict(at=now(),physical_id=spec_id,source=head(),name=name,n=n,updates=limit,
          command='python -B -m p02x.rigid_train '+name,gate=gate,**FLAGS))
    total_falls=total_full=total_limits=0
    for update in range(1,limit+1):
        before=time.perf_counter();rows=[]
        with torch.no_grad():
            for j in range(T):
                o=observe();pi=policy(o);raw=pi.sample();a=raw.tanh()
                target=(neutral+scale*a).clamp(lower,upper)
                # A decision lasts 20 ms. The native PD and physical limits are active every substep.
                ctrl.copy_(target)
                for k in range(10):wp.capture_launch(graph)
                tick.add_(1);phase.add_(.02*2.0*torch.pi*2.4)
                upright=1.-2.*(q[:,4].square()+q[:,5].square())
                fallen=(q[:,2]<.12)|(upright<.36)
                joint_bad=((q[:,7:]<lowj)|(q[:,7:]>highj)).any(1)
                terminal=fallen|joint_bad
                boundary=tick>=cfg['episode_decisions']
                done=terminal|boundary
                speed=v[:,0].clone()
                rew=(1.8*torch.exp(-24*(speed-command[:,0]).square())+.6*upright
                     -.25*v[:,1].square()-.02*v[:,3:6].square().sum(1)
                     -20*(q[:,2]-.29).square()-.008*(last-a).square().sum(1)
                     -.0003*v[:,6:].square().sum(1)-5.*terminal.float())
                last.copy_(a)
                boot=value(observe())
                rows.append((o,raw,pi.log_prob(raw).sum(1),value(o),rew,terminal,done,boot,speed,
                             (speed-command[:,0]).abs(),fallen,joint_bad,boundary&~terminal))
                if done.any():restart(done)
            adv=torch.zeros(n,device=device);returns=[]
            for o,a,lp,old,reward,term,done,boot,*_ in reversed(rows):
                adv=reward+.99*boot*(~term)-old+.99*.95*adv*(~done)
                returns.append(adv+old)
            target_value=torch.cat(returns[::-1])
            o,a,lp,old,reward,term,done,_,speed,err,falls,viol,full=map(torch.cat,zip(*rows))
            adv=target_value-old
            adv=(adv-adv.mean())/(adv.std()+1.e-8)
            check(torch.isfinite(o).all() and torch.isfinite(target_value).all(),'nonfinite native sample')
        for epoch in range(epochs):
            for ids in torch.randperm(len(o),device=device).split(cfg['minibatch']):
                pi=policy(o[ids]);ratio=(pi.log_prob(a[ids]).sum(1)-lp[ids]).exp()
                policy_loss=-torch.minimum(ratio*adv[ids],ratio.clamp(.8,1.2)*adv[ids]).mean()
                value_loss=(value(o[ids])-target_value[ids]).square().mean()
                loss=policy_loss+.5*value_loss-.002*pi.entropy().sum(1).mean()
                opt.zero_grad(set_to_none=True);loss.backward()
                norm=nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);opt.step()
        wp.synchronize();torch.cuda.synchronize()
        total_falls+=int(falls.sum());total_full+=int(full.sum());total_limits+=int(viol.sum())
        elapsed=time.perf_counter()-started
        row=dict(update=update,at=now(),source=head(),physical_id=spec_id,policy_decisions=n*T*update,
             feedback_steps=n*T*10*update,physics_steps=n*T*100*update,elapsed_s=elapsed,
             decisions_s=n*T*update/elapsed,last_update_s=time.perf_counter()-before,
             mean_reward=float(reward.mean()),mean_vx=float(speed.mean()),speed_mae=float(err.mean()),
             falls=int(falls.sum()),joint_limit_events=int(viol.sum()),full_episodes=int(full.sum()),
             total_full=total_full,total_falls=total_falls,total_joint_limit_events=total_limits,
             actor_delta=float((actor[-1].weight-start_weights).norm().detach()),grad_norm=float(norm),
             actor_loss=float(policy_loss.detach()),critic_loss=float(value_loss.detach()),
             torch_peak_mib=torch.cuda.max_memory_allocated()/2**20)
        if update==1 or update%spec['save_every']==0 or update==limit:row['checkpoint']=save_checkpoint(update)
        with (base/'progress.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        put(base/'live.json',row);print(json.dumps(row,allow_nan=False),flush=True)
    result=dict(ok=True,passed=bool(row['actor_delta']>0 and (name=='restore' or total_full>0)),
        restored_from=restored,optimizer_start=first_step,optimizer_end=int(opt.state[params[0]]['step']),
        scope='PPO engineering baseline on rigid Go2, no material action-value claim',**row,**FLAGS)
    put(base/'receipt.json',result)
    return result
if __name__=='__main__':
    print(json.dumps(qualification() if sys.argv[1]=='check' else train(sys.argv[1]),allow_nan=False))

