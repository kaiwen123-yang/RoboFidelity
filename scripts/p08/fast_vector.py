"""P08 independent PPO policies sharing one MJWarp physical batch.

The per-policy loop follows the pinned p07.gait.train. Each coroutine yields
its proposed command and then its reset mask. The coordinator fuses only the
contact-physics work and resets. Local indices, minibatches, likelihood ratios,
GAE, clipping and Adam are private to each lane. No command can reach a
neighboring lane. One actor's action count is 512 x 32 per update.
"""
from p07.common import put,complete,PREFIX
from p08.training_plan import FRESH,BRIDGE
import numpy as np
import hashlib
from types import SimpleNamespace
from p06.support import Evidence
from p07.objectives import Trace,Rewards,curvature
from p06.train import draw,command,channels
from pathlib import Path
import json
import os
import time

from p02x.resident import ROOT, FLAGS
from p02x.storage import check, now
from p02x.ladder import sha
from p03.cmd_common import (N, DT, PHASE, SPEC, UPDATES, Plant, mirror_indices,
                            digest, observation, net, warning_counts, save, check_job as track_job, provenance)

BASE_ARMS=('predict','events','band','coupled')
EXTRA=('holdonly','swaponly','holdband','swapband')
ARMS=BASE_ARMS+EXTRA
SEEDS=(7911,7912,7913,7914,7915,7916)
PROTOCOL=dict(public='S6 keep_avg 45 channels; predictor targets, contact and stop counters are training only',
    objective='S6 predict baseline. events adds 1.6 per actual exchange, 0.35 causal stand shaping + 0.50 after 101 quiet samples; band adds 0.25 squared target curvature in rad',
    extension='holdonly and holdband restrict event/hold term to stops; swaponly and swapband to movement; band suffix enables curvature',
    domains='S6 per-world counter schedule: paired 0..600 ms turn delays, load or hip bias',
    selection='only update 512; all three E12 panels; failures retained')
WRAPPER=ROOT/'scripts/p08/train.py'


def _sample(pol,generator):
    # Normal.sample() with the policy's own generator (same device, sizes and calls).
    import torch
    return torch.normal(pol.loc, pol.scale, generator=generator)


def _bonus(shaping,actual,arm,stopped,xy,swap,terminal):
    import torch
    bonus,locked=shaping.compute(stopped,xy,swap,terminal)
    if actual=='peak':
        sq=(xy*xy).sum(-1)
        diff=torch.exp(-160*sq.amax(0))-torch.exp(-160*sq.mean(0))
        bonus=bonus+(.35*diff)*stopped*(~terminal)
    if actual=='swap':bonus=bonus*(~stopped)
    if arm in ('holdonly','holdband'):bonus=bonus*stopped
    if arm in ('swaponly','swapband'):bonus=bonus*(~stopped)
    return bonus,locked


def _lane(out,rev,actual,seed,sim,cfg,gate,updates,audit,backend):
    import torch
    from torch import nn
    from torch.distributions import Normal
    mode='train' if updates==UPDATES else 'probe'
    arm='coupled' if actual in ('peak','swap') else actual
    wrapper=sha(WRAPPER)
    protocol=dict(PROTOCOL,P08_treatment=actual,P08_mode=mode,updates=updates,
                  wrapper=wrapper,backend=backend)
    put(out/'assignment.json',dict(mode=mode,treatment=actual,seed=seed,base=arm,
                                    updates=updates,protocol=protocol))
    use_bonus=arm in ('events','coupled',*EXTRA)
    use_band=arm in ('band','coupled','holdband','swapband')
    total_updates = updates
    shaping=Rewards(N,'cuda')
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
    # Initial parameter draws follow the frozen actor/critic/aux order.
    # No global RNG is consulted after this point.
    cpu_rng = torch.get_rng_state().clone()
    generator = torch.Generator(device='cuda')
    generator.set_state(torch.cuda.get_rng_state())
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
    spec = dict(SPEC,id='S7-gait',arms=ARMS,seeds=tuple(sorted(set(SEEDS+(seed,)))),updates=updates,eval=(512,),controls=protocol,perturbation='nominal or 3.33-10 N downward or +/-6-15 mrad abduction offset, turn delay 0-600ms',
                first_truncation='300-599 decisions async, then 600')
    start = dict(id=out.name,seed=seed,arm=arm,actual_arm=actual,spec=spec,pilot=mode=='probe',initial_sha256=initial_weights,optimizer_start=0,
                 initial_state_sha256=digest(q,v),support_source=sha(ROOT/"scripts/p07/objectives.py"), prior_support=sha(ROOT/"scripts/p06/support.py"),prior_train=sha(ROOT/"scripts/p06/train.py"),
                 schedule_sha256=digest(plan), distinct_initial_timeouts=int(horizon.unique().numel()),
                 driver=sha(Path(__file__)),source_files=provenance(),device=torch.cuda.get_device_name(),
                 rigid_gate=gate,at=now(),pid=os.getpid(),slots=os.environ['W61_SLOTS'],**FLAGS)
    if arm in EXTRA:
        for base_arm in BASE_ARMS:
            _,record=complete(PREFIX+f'gait-{base_arm}-{seed}')
            check(record['source']=='ed55f192dd8eeaf6d9caf0c5cb27817e32ec1a52' and
                  record['initial_sha256']==initial_weights and record['schedule_sha256']==start['schedule_sha256']
                  and record['optimizer_steps']==16384,'unmatched S7 cohort')
    check(start['source_files']['source']==rev,'provenance mismatch')
    save(out/'start.json',start)

    def observe(cmd):
        g,feedback = channels('keep_avg',v[:,3:6],previous,last)
        return observation(q[:,7:]-sim.neutral,v[:,6:],g,gyro_err,feedback,cmd,phase,'track')

    def restart(done):
        history.reset(done)
        shaping.reset(done)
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
                        rng=cpu_rng,cuda_rng=generator.get_state(),episode_serial=serial,
                        previous_gyro=previous,protocol=protocol,driver=start['driver'],
                        boundary='optimizer and RNG state, restart with independent episodes; no exact simulator snapshot'),tmp)
        tmp.replace(path)
        result = torch.load(path,weights_only=True,map_location='cpu')
        check(result['update']==update and result['initial_sha256']==initial_weights and
              all(torch.equal(w.detach().cpu(), result['actor'][k]) for k,w in actor.state_dict().items())
              and all(torch.equal(w.detach().cpu(),result['critic'][k]) for k,w in critic.state_dict().items())
              and all(int(state['step'])==32*update for state in result['optimizer']['state'].values()),
              'checkpoint round trip')
        return dict(name=path.name, sha256=sha(path), bytes=path.stat().st_size)

    captures={}
    records_audit={}
    def capture(key,value):
        if audit and update==1:
            captures.setdefault(key,[]).append(value.detach().clone())

    previous_boot = None
    t0 = time.perf_counter()
    totals = {}
    first_warning = None
    for update in range(1,total_updates+1):
        begin = time.perf_counter()
        transitions = []; targets=[]; records=[]
        for j in range(cfg['rollout']):
            with torch.no_grad():
                cmd = command(plan,clock)
                x = observe(cmd)
                if previous_boot is not None and j==0:
                    check(torch.equal(previous_boot[~prior_done],x[~prior_done]), 'boot observation drift')
                pol = distribution(x)
                raw = _sample(pol,generator)
                capture('obs',x)
                capture('logits',pol.loc)
                capture('raw',raw)
                a = raw.tanh()
                previous.copy_(v[:,3:6])
            # No torch grad-mode context crosses a coroutine suspension.
            up,fall,bad,warn,feedback_i = yield (a,plan[:,6],plan[:,5])
            with torch.no_grad():
                capture('q',q)
                capture('v',v)
                capture('ctrl',sim.u)
                capture('force',sim.wp.tr)
                capture('xy',sim.wp.xy)
                capture('warning',warn)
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
                check(feedback_i==((update-1)*cfg['rollout']+j+1)*10,'clock')
                lab,quality,swap,supported=history.read(sim.wp.tr,~stopped)
                bonus,locked=_bonus(shaping,actual,arm,stopped,sim.wp.xy,swap,terminal)
                capture('labels',lab)
                capture('swap',swap)
                capture('locked',locked)
                if use_bonus:reward=reward+bonus
                records.append(torch.stack((quality,swap,supported,bonus,locked.float()),1))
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
                capture('done',done)
                capture('terminal',terminal)
                capture('reward',reward)
            changed = yield done
            if changed:
                with torch.no_grad():
                    restart(done)
        with torch.no_grad():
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
        capture('adv',adv)
        capture('values',values)
        labels=torch.cat(targets)
        mechanics=torch.cat(records)
        check(torch.isfinite(mechanics).all().item()and torch.isfinite(labels).all().item(),'nonfinite contact')
        for _ in range(cfg['epochs']):
            for ids in torch.randperm(len(x),device='cuda',generator=generator).split(cfg['minibatch']):
                capture('perm',ids)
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
                penalty=curvature(actor,x,ids,done,N,sim.scale)
                loss=loss+.30*prediction_loss+(.25 if use_band else 0.)*penalty
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                norm = nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                if audit and update==1:
                    capture('gradient',torch.cat([p.grad.reshape(-1) for p in params]))
                    capture('grad_norm',norm)
                optimizer.step()
        torch.cuda.synchronize()
        if audit:
            if update==1:
                for key,parts in captures.items():
                    records_audit[key]=torch.stack(parts).cpu().numpy()
                captures.clear()
            for key,val in [('parameters',torch.cat([p.detach().reshape(-1) for p in params])),
                            ('serial',serial),('plan',plan),('cuda_rng',generator.get_state())]:
                records_audit.setdefault(key,[]).append(val.cpu().numpy().copy())
        flags_count = warning_counts(flags)
        if flags_count['any'] and first_warning is None:
            hit = int(torch.nonzero(flags,as_tuple=False)[0,0])
            first_warning = dict(update=update, decision=hit//N, world=hit%N, bits=int(flags[hit]))
        stat = dict(falls=int(falls.sum()),joint_limit_events=int(violations.sum()),complete=int(complete.sum()),
             partial=int(partial.sum()),stop=int(stop.sum()),recovery=int(restart_mask.sum()),cue=int(pulse.sum()),
             left=int(left.sum()),right=int(right.sum()),**{'warn_'+k:v for k,v in flags_count.items()})
        stat.update(exchange_events=int(mechanics[:,1].sum()),supported=int(mechanics[:,2].sum()),locked_windows=int(mechanics[:,4].sum()))
        for k,window_count in stat.items():
            totals[k] = totals.get(k,0)+window_count
        decisions = update*N*cfg['rollout']
        elapsed = time.perf_counter()-t0
        row = dict(id=out.name,source=start['source_files']['source'],update=update,at=now(),policy_decisions=decisions,
            feedback_steps=decisions*10,physics_steps=decisions*100,optimizer_steps=int(optimizer.state[params[0]]['step']),
            curvature_rad2=float(penalty.detach()),auxiliary_loss=float(prediction_loss.detach()),contrast=float(mechanics[:,0].mean()),bonus=float(mechanics[:,3].mean())if use_bonus else 0.,
            mean_reward=float(r.mean()),speed_mae=float(speed_abs.mean()),abs_lateral=float(lat_abs.mean()),
            heading_mae=float(yaw_abs.mean()),actor_delta=float((actor[-1].weight.detach()-start_readout).norm()),
            actor_loss=float(surrogate.detach()),critic_loss=float(vloss.detach()),grad_norm=float(norm),
            mirror_residual=float(symmetry.detach()),totals=totals,counts=stat,first_warning=first_warning,
            elapsed_s=elapsed,decisions_s=decisions/elapsed,last_update_s=time.perf_counter()-begin,
            torch_peak_mib=torch.cuda.max_memory_allocated()/2**20,reserved=torch.cuda.max_memory_reserved()//(2**20))
        check(row['actor_delta']>0 and row['optimizer_steps']==32*update,'missing update')
        if update==1 or update%64==0 or update==total_updates:
            row['checkpoint'] = checkpoint(update)
        with (out/'progress.jsonl').open('a') as f:
            f.write(json.dumps(row,allow_nan=False)+'\n')
            f.flush()
            os.fsync(f.fileno())
        save(out/'live.json',row)
        print(json.dumps(row,allow_nan=False),flush=True)
        # Update-level barrier includes all lane optimizers and readback.
        yield None
    check(update==total_updates and 'checkpoint' in row and row['checkpoint']['name']==f'update-{total_updates:06d}.pt' and sha(out/row['checkpoint']['name'])==row['checkpoint']['sha256'],'terminal checkpoint not recorded')
    result = dict(row,ok=True,passed=False,arm=arm,seed=seed,driver=start['driver'],training_complete=True,initial_sha256=initial_weights,
             schedule_sha256=start['schedule_sha256'],scope='rigid command PPO, numerical warning windows retained',**FLAGS)
    if audit:
        np.savez_compressed(out/'audit.npz',**records_audit)
    state=torch.load(out/row['checkpoint']['name'],weights_only=True,map_location='cpu')
    check(state['protocol']==protocol and state['seed']==seed and state['update']==updates
          and state['treatment']==arm and torch.equal(state['cuda_rng'],generator.get_state())
          and torch.equal(state['rng'],cpu_rng),'lane checkpoint')
    h=hashlib.sha256()
    for k,v in sorted(state['actor'].items()):
        h.update(k.encode());h.update(v.contiguous().numpy().tobytes())
    signature=hashlib.sha256(json.dumps([result[k] for k in
              ('initial_sha256','schedule_sha256','optimizer_steps','physics_steps')]).encode()).hexdigest()
    return dict(result,actual_arm=actual,mode=mode,signature=signature,actor_hash=h.hexdigest(),physical=0,positions=0,
                status='probe' if mode=='probe' else 'trained',wrapper=wrapper,backend=backend)


def _active_resets(sim,masks):
    """One reset call, with explicit checks that peers outside the mask are unchanged."""
    import torch
    active=torch.stack([m.any() for m in masks]).tolist()
    if any(active):
        mask=torch.cat(masks)
        saved=sim.q[~mask].clone(),sim.v[~mask].clone()
        sim.reset(mask)
        check(torch.equal(sim.q[~mask],saved[0]) and torch.equal(sim.v[~mask],saved[1]),
              'reset affected a neighboring world')
    return active


def _run(sim,lanes,updates,rollout):
    """All slices are disjoint. No implicit union of losses or episode schedules."""
    import torch
    offsets=[slice(j*N,(j+1)*N) for j in range(len(lanes))]
    check(sim.n==N*len(lanes),'batch shape')
    t0=time.perf_counter()
    for update in range(1,updates+1):
        proposals=[next(lane) for lane in lanes]
        for j in range(rollout):
            with torch.no_grad():
                actions,bias,down=(torch.cat(group,0) for group in zip(*proposals))
                check(actions.shape==(sim.n,12) and bias.shape==down.shape==(sim.n,),'input packing')
                up,fall,bad,invalid,warn=sim.step(actions,bias,down)
                if bool(invalid.any()):
                    failed=int(invalid.nonzero()[0,0])
                    raise ValueError(f'nonfinite plant at update {update} action {j} lane {failed//N} world {failed%N}')
                # Copy the 10 feedback rows back into the original per-actor
                # strides. Never let tensor layout select a different reduction.
                if len(lanes)>1:
                    for z,sl in zip(sim.vector_traces,offsets):
                        z.tr.copy_(sim.wp.tr[:,sl])
                        z.xy.copy_(sim.wp.xy[:,sl])
            masks=[lane.send((up[sl],fall[sl],bad[sl],warn[sl],sim.wp.i))
                   for lane,sl in zip(lanes,offsets)]
            with torch.no_grad():
                active=_active_resets(sim,masks)
            proposals=[lane.send(flag) for lane,flag in zip(lanes,active)]
        check(all(v is None for v in proposals),'missing update barrier')
    sim.wp.synchronize()
    elapsed=time.perf_counter()-t0
    records=[]
    for lane in lanes:
        try:
            next(lane)
        except StopIteration as completed:
            records.append(completed.value)
        else:
            raise RuntimeError('policy did not report completion')
    return records,elapsed


def _validate(paths,specs,updates):
    check(len(paths)==len(specs) and len(paths) in (1,2),'one or two paths')
    check(type(updates) is int and 1<=updates<=UPDATES,'budget')
    check(len(set(p.resolve() for p in paths))==len(paths),'duplicate lane output')
    for p,(actual,seed) in zip(paths,specs):
        check(type(seed) is int and ((actual in FRESH and 8011<=seed<=8016) or
              (actual in BRIDGE and 7914<=seed<=7916) or
              (updates<UPDATES and actual=='coupled' and 8111<=seed<=8134)),'unregistered policy')
        check(p.is_dir() and not p.is_symlink() and not any((p/name).exists() for name in
              ('assignment.json','start.json','live.json','progress.jsonl','result.json','backend.json')),
              'output already started')


def train_many(paths,rev,specs,updates=512,*,graph=False,audit=False):
    """Train lanes [(actual_arm,seed),...] in a W61 lease.

    The caller owns job identity, paths, and result.json finalization. Returned
    records are in input order. No on-the-fly retry after a failed transition.
    """
    import torch
    from p02x.rigid_train import qualification
    paths=[Path(p) for p in paths]
    specs=list(specs)
    _validate(paths,specs,updates)
    check(torch.is_grad_enabled() and os.getenv('W61_SLOTS') and os.getenv('CODEX_HOOK')=='0',
          'leased, gradient-enabled D57 process required')
    started=time.perf_counter()
    cfg=track_job('track',7321)
    gate=qualification()
    check(gate['passed'] and (N,UPDATES)==(512,512),'physics qualification or budget')
    torch.set_num_threads(1)
    sim=Plant(N*len(specs),cfg)
    sim.wp=Trace(sim)
    controller=None
    if graph:
        from p08.fast_graph import install
        controller=install(sim)
    lanes=[]
    sim.vector_traces=[]
    backend=sha(Path(__file__))
    for i,(path,(actual,seed)) in enumerate(zip(paths,specs)):
        sl=slice(i*N,(i+1)*N)
        traces=(sim.wp if len(paths)==1 else
                SimpleNamespace(tr=torch.empty_like(sim.wp.tr[:,sl],memory_format=torch.contiguous_format),
                                xy=torch.empty_like(sim.wp.xy[:,sl],memory_format=torch.contiguous_format)))
        sim.vector_traces.append(traces)
        local=SimpleNamespace(q=sim.q[sl],v=sim.v[sl],u=sim.u[sl],neutral=sim.neutral,scale=sim.scale,
                              q0=sim.q0,wp=traces)
        lanes.append(_lane(path,rev,actual,seed,local,cfg,gate,updates,audit,backend))
    rows,elapsed=_run(sim,lanes,updates,cfg['rollout'])
    evidence=dict(version=backend,worlds=sim.n,worlds_per_lane=N,lanes=len(rows),
                  rollout=cfg['rollout'],updates=updates,specs=specs,audit=audit,
                  simulation_decisions=sim.n*updates*cfg['rollout'],
                  feedback_per_world=sim.wp.i,wall_s=time.perf_counter()-started,
                  update_wall_s=elapsed,graph=controller.stats() if controller is not None else None)
    check(sim.wp.i==10*updates*cfg['rollout'] and len(rows)==len(specs),'joint budget')
    for i,(out,r) in enumerate(zip(paths,rows)):
        check(r['optimizer_steps']==32*updates and r['physics_steps']==1638400*updates and
              r['policy_decisions']==16384*updates and r['feedback_steps']==163840*updates,'lane budget')
        check((r['actual_arm'],r['seed'])==tuple(specs[i]) and r['id']==out.name and r['source']==rev,
              'lane identity')
        put(out/'backend.json',dict(evidence,index=i,world_offset=i*N))
        r.update(backend_record=sha(out/'backend.json'),lane=i,lanes=len(rows),shared_wall_s=evidence['wall_s'])
    return rows
