"""P04-dev-E12 paired 2x2 observation ablation of P03 E09 track."""
from pathlib import Path
import json
import os
import sys
import time
import traceback

from p02x.resident import ROOT, FLAGS
from p02x.storage import check, now
from p02x.ladder import sha
from p03.cmd_common import (N, DT, PHASE, SPEC, UPDATES, Plant, draw, command, mirror_indices,
                            digest, observation, net, warning_counts, save, check_job as track_job, provenance)

ARMS = ('keep_raw','drop_raw','keep_avg','drop_avg')
SEEDS = (7321,7422,7523)
BASE_ID = 'P03-dev-E09-track-7321'
BASE_DIR = ROOT.parent/'MCP-RL-p03-339f26553b45'/'work/p03'/BASE_ID
BASE_SHA = '90c8a504d317a9e2b6f433bf45d02cbb416641c7177ad50044112812f2a0c96d'
PROTOCOL = dict(
    reward='E09 track unchanged, including action slew based on actual previous action',
    keep='previous actor target', drop='12 zero slots in both actor and critic',
    raw='instantaneous gyro xyz', avg='(gyro[t] + gyro[t-1])/2, 20 ms separation, repeat reset sample at t=0',
    common='45 channels, raw heading error integrator and current command unchanged, no preview',
    scope='Fresh PPO per trainable cell. Paired initial weights and episode schedule within each seed. '
          'E09 schedule has cross-field correlations. Early terminations change exposure.',
    reuse='keep_raw 7321 is the existing E09 track checkpoint, never train again')


def key(arm,seed):
    return f'P04-dev-E12-{arm}-{seed}'


def config(arm,seed):
    check(arm in ARMS and seed in SEEDS, 'unregistered E12 cell')
    # Reuse only the original frozen configuration gate, never its RNG seed.
    cfg = track_job('track',7321)
    check((N,UPDATES,DT,cfg['lr'])==(512,512,.02,.0003), 'E09 budget drift')
    return cfg


def channels(arm,current,previous,last):
    # previous is advanced once per *action*, never per bootstrap observation.
    gyro = .5*(current+previous) if arm.endswith('_avg') else current
    return gyro, last if arm.startswith('keep_') else last.new_zeros(last.shape)


def baseline():
    from p02x.resident import read
    receipt = read(BASE_DIR/'receipt.json')
    start = read(BASE_DIR/'start.json')
    check(receipt['id']==BASE_ID and receipt['training_complete'] and
          receipt['checkpoint']['sha256']==BASE_SHA==sha(BASE_DIR/'update-000512.pt') and
          receipt['optimizer_steps']==16384 and receipt['policy_decisions']==8388608 and
          start['driver']==sha(ROOT/'scripts/p03/cmd_train.py') and
          all(start['source_files'][k]==v for k,v in provenance().items() if k!='source'),
          'baseline identity or environment drift')
    return receipt


def train(arm,seed,out):
    from p02x.rigid_train import qualification
    import torch
    from torch import nn
    from torch.distributions import Normal
    gate = qualification()
    cfg = config(arm,seed)
    check(gate['passed'] and not (arm=='keep_raw' and seed==7321), 'reuse track 7321, do not retrain')
    prior = baseline()
    total_updates = UPDATES
    torch.set_num_threads(1)
    sim = Plant(N,cfg)
    q,v = sim.q,sim.v
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    actor,critic = net(12),net(1)
    logstd = nn.Parameter(torch.full((12,),-.9,device='cuda'))
    params = [*actor.parameters(),*critic.parameters(), logstd]
    optimizer = torch.optim.Adam(params,lr=cfg['lr'], eps=1.e-5)
    check(not optimizer.state, 'optimizer not fresh')
    initial_weights = digest(*params)
    start_readout = actor[-1].weight.detach().clone()
    index = torch.arange(N,device='cuda')
    serial = torch.zeros_like(index)
    plan = draw(index,serial,seed)
    check(torch.equal(plan[::2,2],-plan[1::2,2]) and torch.equal(plan[::2,6],-plan[1::2,6])
          and torch.equal(plan[::2,3:6],plan[1::2,3:6]), 'unpaired schedule')
    clock = torch.zeros_like(index)
    horizon = plan[:,8].long().clone()
    phase = plan[:,7].clone()
    heading = torch.zeros(N,device='cuda')
    gyro_err = torch.zeros_like(heading)
    reference = q[:,:2].clone()
    last = torch.zeros(N,12,device='cuda')
    ix,sign = mirror_indices('cuda')
    previous = v[:,3:6].clone()
    if seed==7321:
        check((initial_weights,digest(plan))==(prior['initial_sha256'],prior['schedule_sha256']),
              'E09 paired starting state mismatch')
    spec = dict(SPEC,id='P04-dev-E12',arms=ARMS,seeds=SEEDS,eval=(512,),controls=PROTOCOL,
                first_truncation='300-599 decisions async, then 600')
    start = dict(id=out.name,seed=seed,arm=arm,spec=spec,pilot=False,initial_sha256=initial_weights,optimizer_start=0,
                 initial_state_sha256=digest(q,v),baseline_sha256=BASE_SHA,
                 schedule_sha256=digest(plan), distinct_initial_timeouts=int(horizon.unique().numel()),
                 driver=sha(Path(__file__)),source_files=provenance(),device=torch.cuda.get_device_name(),
                 rigid_gate=gate,at=now(),pid=os.getpid(),slots=os.environ['W61_SLOTS'],**FLAGS)
    save(out/'start.json',start)

    def observe(cmd):
        g,feedback = channels(arm,v[:,3:6],previous,last)
        return observation(q[:,7:]-sim.neutral,v[:,6:],g,gyro_err,feedback,cmd,phase,'track')

    def restart(done):
        before = q[~done].clone(),v[~done].clone()
        sim.reset(done)
        check(torch.equal(q[~done],before[0]) and torch.equal(v[~done],before[1]),'neighbor reset')
        serial[done] += 1
        params = draw(index[done],serial[done],seed)
        plan[done] = params
        phase[done] = params[:,7]
        horizon[done] = 600
        clock[done] = 0
        heading[done] = 0.
        gyro_err[done] = 0.
        reference[done] = sim.q0[:2]
        last[done] = 0.
        previous[done] = v[done,3:6]

    def distribution(inputs):
        return Normal(actor(inputs),logstd.exp(),validate_args=False)

    def checkpoint(update):
        path = out/f'update-{update:06d}.pt'
        tmp = out/'pending.pt'
        torch.save(dict(actor=actor.state_dict(),critic=critic.state_dict(),optimizer=optimizer.state_dict(),
                        logstd=logstd.detach(),seed=seed,arm=arm,update=update,source_files=start['source_files'],
                        initial_sha256=initial_weights,schedule_sha256=start['schedule_sha256'],
                        rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),episode_serial=serial,
                        previous_gyro=previous,protocol=PROTOCOL,driver=start['driver'],
                        boundary='optimizer and RNG state, restart with independent episodes; no exact simulator snapshot'),tmp)
        tmp.replace(path)
        result = torch.load(path,weights_only=True,map_location='cpu')
        check(result['update']==update and result['initial_sha256']==initial_weights and
              all(torch.equal(w.detach().cpu(), result['actor'][k]) for k,w in actor.state_dict().items())
              and all(torch.equal(w.detach().cpu(),result['critic'][k]) for k,w in critic.state_dict().items())
              and all(int(state['step'])==32*update for state in result['optimizer']['state'].values()),
              'checkpoint round trip')
        return dict(name=path.name, sha256=sha(path), bytes=path.stat().st_size)

    previous_boot = None
    t0 = time.perf_counter()
    totals = {}
    first_warning = None
    for update in range(1,total_updates+1):
        begin = time.perf_counter()
        transitions = []
        with torch.no_grad():
            for j in range(cfg['rollout']):
                cmd = command(plan,clock)
                x = observe(cmd)
                if previous_boot is not None and j==0:
                    check(torch.equal(previous_boot[~prior_done],x[~prior_done]), 'boot observation drift')
                pol = distribution(x)
                raw = pol.sample()
                a = raw.tanh()
                previous.copy_(v[:,3:6])
                up,fall,bad,invalid,warn = sim.step(a,plan[:,6],plan[:,5])
                check(not bool(invalid.any()),'nonfinite plant, retain ticket for review')
                terminal = fall|bad
                speed,omega,cue = cmd.unbind(1)
                stopped = speed==0
                resuming = (clock>=plan[:,4]) & (clock<plan[:,4]+30)
                # Current command is public. Post-step motion is reward only.
                heading.add_(DT*omega)
                gyro_err.add_(DT*(v[:,5]-omega))
                c,s = heading.cos(),heading.sin()
                reference += DT*torch.stack((speed*c,speed*s),1)
                forward = c*v[:,0]+s*v[:,1]
                lateral = -s*v[:,0]+c*v[:,1]
                delta = q[:,:2]-reference
                cross = -s*delta[:,0]+c*delta[:,1]
                w,xq,yq,zq = q[:,3:7].unbind(1)
                yaw = torch.atan2(2*(w*zq+xq*yq),1.-2*(yq*yq+zq*zq))
                err = (forward-speed).abs()
                reward = (1.8*torch.exp(-24*err.square())+.60*up
                          +.52*torch.exp(-6.*(v[:,5]-omega).square())
                          -.55*(1.-torch.exp(-42*lateral.square()))-.30*(1.-torch.exp(-10*cross.square()))
                          -.35*(1.-torch.exp(-8*(yaw-heading).square()))-.25*lateral.square()
                          -.02*v[:,3:5].square().sum(1)-20*(q[:,2]-.29).square()
                          -.008*(last-a).square().sum(1)-.0003*v[:,6:].square().sum(1)-5.*terminal.float())
                last.copy_(a)
                phase.add_(PHASE)
                clock.add_(1)
                timeout = clock>=horizon
                done = terminal|timeout
                previous_boot = observe(command(plan,clock))
                prior_done = done
                boot = critic(previous_boot).flatten()
                transitions.append((x,raw,pol.log_prob(raw).sum(1),critic(x).flatten(),reward,terminal,done,boot,
                    fall,bad,timeout&~terminal&(horizon==600),timeout&~terminal&(horizon<600),
                    err,lateral.abs(),(yaw-heading).abs(),stopped,resuming,cue>0,omega>0,omega<0,warn))
                if bool(done.any()):
                    restart(done)
            adv = torch.zeros_like(heading)
            returns = []
            for x,a,lp,old,r,term,done,boot,*_ in reversed(transitions):
                adv = r+.99*boot*(~term)-old+.99*.95*adv*(~done)
                returns.append(adv+old)
            values = torch.cat(returns[::-1])
            (x,a,lp,old,r,term,done,_,falls,violations,complete,partial,speed_abs,lat_abs,yaw_abs,
             stop,restart_mask,pulse,left,right,flags) = map(torch.cat,zip(*transitions))
            adv = values-old
            adv = (adv-adv.mean())/(adv.std()+1e-8)
            check(bool(torch.isfinite(values).all()) and bool(torch.isfinite(x).all()),'nonfinite rollout')
        for _ in range(cfg['epochs']):
            for ids in torch.randperm(len(x),device='cuda').split(cfg['minibatch']):
                obs = x[ids]
                policy = distribution(obs)
                ratio = (policy.log_prob(a[ids]).sum(1)-lp[ids]).exp()
                surrogate = -torch.minimum(ratio*adv[ids],ratio.clamp(.8,1.2)*adv[ids]).mean()
                vf = critic(obs).flatten()
                vloss = (vf-values[ids]).square().mean()
                # All arms execute the same extra forward pass. There are no extra
                # environment transitions or PPO gradients from relabeled actions.
                reflected = obs[:,ix]*sign
                symmetry = (actor(reflected).tanh()-policy.mean.tanh()[:,ix[:12]]*sign[:12]).square().mean()
                coeff = 0.
                loss = surrogate+.5*vloss-.002*policy.entropy().sum(1).mean()+coeff*symmetry
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                norm = nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                optimizer.step()
        sim.wp.synchronize()
        torch.cuda.synchronize()
        flags_count = warning_counts(flags)
        if flags_count['any'] and first_warning is None:
            hit = int(torch.nonzero(flags,as_tuple=False)[0,0])
            first_warning = dict(update=update, decision=hit//N, world=hit%N, bits=int(flags[hit]))
        stat = dict(falls=int(falls.sum()),joint_limit_events=int(violations.sum()),complete=int(complete.sum()),
             partial=int(partial.sum()),stop=int(stop.sum()),recovery=int(restart_mask.sum()),cue=int(pulse.sum()),
             left=int(left.sum()),right=int(right.sum()),**{'warn_'+k:v for k,v in flags_count.items()})
        for k,window_count in stat.items():
            totals[k] = totals.get(k,0)+window_count
        decisions = update*N*cfg['rollout']
        elapsed = time.perf_counter()-t0
        row = dict(id=out.name,source=start['source_files']['source'],update=update,at=now(),policy_decisions=decisions,
            feedback_steps=decisions*10,physics_steps=decisions*100,optimizer_steps=int(optimizer.state[params[0]]['step']),
            mean_reward=float(r.mean()),speed_mae=float(speed_abs.mean()),abs_lateral=float(lat_abs.mean()),
            heading_mae=float(yaw_abs.mean()),actor_delta=float((actor[-1].weight.detach()-start_readout).norm()),
            actor_loss=float(surrogate.detach()),critic_loss=float(vloss.detach()),grad_norm=float(norm),
            mirror_residual=float(symmetry.detach()),totals=totals,counts=stat,first_warning=first_warning,
            elapsed_s=elapsed,decisions_s=decisions/elapsed,last_update_s=time.perf_counter()-begin,
            torch_peak_mib=torch.cuda.max_memory_allocated()/2**20)
        check(row['actor_delta']>0 and row['optimizer_steps']==32*update,'missing update')
        if update==1 or update%64==0 or update==total_updates:
            row['checkpoint'] = checkpoint(update)
        with (out/'progress.jsonl').open('a') as f:
            f.write(json.dumps(row,allow_nan=False)+'\n')
            f.flush()
            os.fsync(f.fileno())
        save(out/'live.json',row)
        print(json.dumps(row,allow_nan=False),flush=True)
    check(update==total_updates and 'checkpoint' in row and row['checkpoint']['name']==f'update-{total_updates:06d}.pt' and sha(out/row['checkpoint']['name'])==row['checkpoint']['sha256'],'terminal checkpoint not recorded')
    result = dict(row,ok=True,passed=False,arm=arm,seed=seed,driver=start['driver'],training_complete=True,initial_sha256=initial_weights,
             schedule_sha256=start['schedule_sha256'],scope='rigid command PPO, numerical warning windows retained',**FLAGS)
    save(out/'receipt.json',result)


if __name__=='__main__':
    name,number = sys.argv[1],int(sys.argv[2])
    config(name,number)
    check((name,number)!=('keep_raw',7321),'existing E09 track, never train this cell')
    path = ROOT/'work/p04'/key(name,number)
    path.mkdir(parents=True,exist_ok=False)
    try:
        train(name,number,path)
    except BaseException:
        save(path/'interruption.json',dict(at=now(),error=traceback.format_exc(),passed=False,**FLAGS))
        raise
