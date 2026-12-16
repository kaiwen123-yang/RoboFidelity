"""S6 coupled contact-supervised PPO, derived from the P04 E12 optimizer."""
from p06.common import run,put
from p06.support import ForceTrace,Evidence
from pathlib import Path
import json
import os
import sys
import time
import traceback

from p02x.resident import ROOT, FLAGS
from p02x.storage import check, now
from p02x.ladder import sha
from p03.cmd_common import (N, DT, PHASE, SPEC, UPDATES, Plant, draw as original_draw, command as original_command, mirror_indices,
                            digest, observation, net, warning_counts, save, check_job as track_job, provenance)

ARMS=('both','base','exchange','predict')
SEEDS=(7811,7812,7813,7814,7815,7816,7817,7818,7819)
PROTOCOL=dict(public='same 45 channels as keep_avg',hidden='500Hz contact provided to reward and auxiliary training only',
    objective='Base tracking, 0.15 dense load contrast plus 0.8 exchange bonus when enabled. Auxiliary MSE coefficient 0.30.',
    domains='paired delay of second turn 0..30 policy ticks, up to 10 N vertical force, 15 mrad abduction offset',
    selection='512 updates, no checkpoint selection')
def draw(index,serial,seed):
    import torch
    plan=original_draw(index,serial,seed)
    # Independent counter-based schedules for each mirrored pair. No access to future command in observation.
    j=((index//2+1)*2654435761+(serial+1)*1664525+seed*1013904223)&0xffffffff
    j=((j^(j>>16))*2246822519)&0xffffffff
    delay=((j>>8)%31).float()
    plan[:,5]*=1.6666666
    plan[:,6]*=1.5
    return torch.cat([plan,delay[:,None]],1)
def command(plan,clock):
    import torch
    cmd=original_command(plan,clock)
    rel=clock-plan[:,4]
    yaw=torch.where((rel>=plan[:,9])&(rel<plan[:,9]+145),-plan[:,2],0.)
    cmd[:,1]=torch.where(rel>=0,yaw,cmd[:,1])
    return cmd
def config(arm,seed):
    check(arm in ARMS and seed in SEEDS,'S6 identity')
    return track_job('track',7321)

def channels(arm,current,previous,last):
    # previous is advanced once per *action*, never per bootstrap observation.
    gyro = .5*(current+previous) if arm.endswith('_avg') else current
    return gyro, last if arm.startswith('keep_') else last.new_zeros(last.shape)


def train(out,rev,arm,seed):
    from p02x.rigid_train import qualification
    import torch
    from torch import nn
    from torch.distributions import Normal
    gate = qualification()
    cfg = config(arm,seed)
    check(gate['passed'] and seed in SEEDS, 'unqualified training environment')
    use_bonus=arm in ('exchange','both')
    use_aux=arm in ('predict','both')
    total_updates = UPDATES
    torch.set_num_threads(1)
    sim = Plant(N,cfg)
    sim.wp=ForceTrace(sim)
    history=Evidence(N,'cuda')
    q,v = sim.q,sim.v
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    actor,critic = net(12),net(1)
    logstd = nn.Parameter(torch.full((12,),-.9,device='cuda'))
    aux=nn.Sequential(nn.Linear(140,96),nn.ELU(),nn.Linear(96,6)).cuda()
    # PPO and predictive gradients meet in the same actor trunk, never input simulated ground truth to the policy.
    trunk=actor[:-1]
    params = [*actor.parameters(),*critic.parameters(), logstd,*aux.parameters()]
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
    spec = dict(SPEC,id='S6-gait',arms=ARMS,seeds=SEEDS,eval=(512,),controls=PROTOCOL,perturbation='nominal or 3.33-10 N downward or +/-6-15 mrad abduction offset, turn delay 0-600ms',
                first_truncation='300-599 decisions async, then 600')
    start = dict(id=out.name,seed=seed,arm=arm,spec=spec,pilot=False,initial_sha256=initial_weights,optimizer_start=0,
                 initial_state_sha256=digest(q,v),support_source=sha(Path(__file__).with_name("support.py")),
                 schedule_sha256=digest(plan), distinct_initial_timeouts=int(horizon.unique().numel()),
                 driver=sha(Path(__file__)),source_files=provenance(),device=torch.cuda.get_device_name(),
                 rigid_gate=gate,at=now(),pid=os.getpid(),slots=os.environ['W61_SLOTS'],**FLAGS)
    save(out/'start.json',start)

    def observe(cmd):
        g,feedback = channels('keep_avg',v[:,3:6],previous,last)
        return observation(q[:,7:]-sim.neutral,v[:,6:],g,gyro_err,feedback,cmd,phase,'track')

    def restart(done):
        before = q[~done].clone(),v[~done].clone()
        sim.reset(done)
        history.reset(done)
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
        torch.save(dict(actor=actor.state_dict(),critic=critic.state_dict(),aux=aux.state_dict(),optimizer=optimizer.state_dict(),
                        logstd=logstd.detach(),seed=seed,arm='keep_avg',treatment=arm,update=update,source_files=start['source_files'],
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
        transitions = []; targets=[]; records=[]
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
                check(sim.wp.i==((update-1)*cfg['rollout']+j+1)*10,'clock')
                lab,quality,swap,supported=history.read(sim.wp.tr,~stopped)
                bonus=(.15*quality+.80*swap)*(~terminal)
                if use_bonus:reward=reward+bonus
                records.append(torch.stack((quality,swap,supported,bonus),1))
                targets.append(lab)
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
        labels=torch.cat(targets)
        mechanics=torch.cat(records)
        check(torch.isfinite(mechanics).all().item()and torch.isfinite(labels).all().item(),'nonfinite contact')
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
                prediction=aux(torch.cat([trunk(obs),a[ids].tanh()],1))
                prediction_loss=(prediction-labels[ids]).square().mean()
                coeff = 0.
                loss = surrogate+.5*vloss-.002*policy.entropy().sum(1).mean()+coeff*symmetry
                loss=loss+(.30 if use_aux else 0.)*prediction_loss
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
        stat.update(exchange_events=int(mechanics[:,1].sum()),supported=int(mechanics[:,2].sum()))
        for k,window_count in stat.items():
            totals[k] = totals.get(k,0)+window_count
        decisions = update*N*cfg['rollout']
        elapsed = time.perf_counter()-t0
        row = dict(id=out.name,source=start['source_files']['source'],update=update,at=now(),policy_decisions=decisions,
            feedback_steps=decisions*10,physics_steps=decisions*100,optimizer_steps=int(optimizer.state[params[0]]['step']),
            auxiliary_loss=float(prediction_loss.detach()),contrast=float(mechanics[:,0].mean()),bonus=float(mechanics[:,3].mean())if use_bonus else 0.,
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
    return result


if __name__=='__main__':
    name,number=sys.argv[1],int(sys.argv[2])
    run(f'gait-{name}-{number}',train,name,number)
