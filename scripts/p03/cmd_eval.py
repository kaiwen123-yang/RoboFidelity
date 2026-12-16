"""Independent E09 checkpoint evaluator. All frozen arms get the same two 384-world panels."""
from pathlib import Path
import argparse
import math
import json
import os
import traceback
import time
import numpy as np
from p02x.resident import ROOT, PLAN, read, FLAGS
from p02x.storage import check, now
from p02x.ladder import sha
from p03.cmd_common import (EVAL, DT, PHASE, Plant, net, warning_counts, observation,
                            check_job, save, digest, provenance, mirror_indices)

STEPS = 600
NEW_SEED = 873251
STRATA = ('turn','stop_short','stop_long','load','bias','unseen_combo')
NEW_RULE = dict(seed=NEW_SEED, perturbation='load=5 N at trunk COM, bias=+/-8 mrad abduction command',
        unseen='8 N together with signed 12 mrad bias, 0.27 m/s, 0.38 rad/s, +/-0.04 m/s initial lateral velocity',
        horizons='12 s; contact, command and solver clocks have same definitions as training',
        stop='<=0.05 m/s planar speed for 11 consecutive decision endpoints before cue',
        recovery='>=0.8 of requested forward speed for 11 consecutive decision endpoints in 1.5 s and >=half nominal progress in 1 s',
        denominator='all scheduled cases. Failure or incomplete horizon counts as failed stop/recovery.',
        cue='8 frames from release. No command preview. Each right case mirrors its left partner.',
        scope='Rigid commanded restart only. No WBC support or field qualification.')


def matrix(panel):
    groups = read(PLAN/'evaluation-repair.json')
    if panel=='legacy':
        names = groups['groups']
        n = groups['matched_per_group']
        rng = np.random.default_rng(groups['seed'])
    else:
        names = [k+'_'+d for k in STRATA for d in ('left','right')]
        n = 32
        rng = np.random.default_rng(NEW_SEED)
    total = n*len(names)
    check(total==384,'matrix cardinality')
    phi = rng.uniform(0.,2.*np.pi,n)
    speed = rng.uniform(.12,.25,n)
    phases = np.tile(phi,len(names))
    req = np.tile(speed,(STEPS,len(names)))
    turn,pulse,bias,down = [np.zeros_like(req) for _ in range(4)]
    yaw0 = np.zeros(total)
    vy0 = np.zeros(total)
    stop = np.full(total,-1,dtype=int)
    restart = stop.copy()
    omega = rng.uniform(.16,.30,n)
    wait_start = rng.integers(165,216,n)
    if panel=='legacy':
        for i,key in enumerate(names):
            z = slice(i*n,(i+1)*n)
            if key=='switch':
                req[:,z] = np.repeat(groups['switch_m_s'],STEPS//4)[:,None]
            if key.startswith('yaw'):
                yaw0[z] = np.deg2rad(float(key[3:]))
            if key.startswith('vy'):
                vy0[z] = float(key[2:])
    else:
        for i,name in enumerate(names):
            group,direction = name.rsplit('_',1)
            sign = 1 if direction=='left' else -1
            z = slice(i*n,(i+1)*n)
            if sign<0:
                phases[z] += math.pi
            if group in ('load','unseen_combo'):
                down[:,z] = 8. if group=='unseen_combo' else 5.
            if group in ('bias','unseen_combo'):
                bias[:,z] = sign*(.012 if group=='unseen_combo' else .008)
            if group=='unseen_combo':
                vy0[z] = sign*.04
            for j in range(n):
                w = i*n+j
                start = int(wait_start[j])
                rate = sign*(.38 if group=='unseen_combo' else omega[j])
                turn[45:start,w] = rate
                if group=='turn':
                    req[start:,w] = .37-speed[j]
                    turn[start+30:start+160,w] = -rate
                    continue
                duration = {'stop_short':20,'stop_long':100,'unseen_combo':100}.get(group,50)
                release = start+duration
                stop[w],restart[w] = start,release
                req[start:release,w] = 0.
                req[release:,w] = .27 if group=='unseen_combo' else .37-speed[j]
                turn[release:release+145,w] = -rate
                pulse[release:release+8,w] = 1.
        for y in (req,pulse,down,turn,bias):
            pairs = y.reshape(STEPS,len(STRATA),2,n)
            sign = -1 if y is turn or y is bias else 1
            check(np.array_equal(pairs[:,:,0],sign*pairs[:,:,1]),'mirror task')
    return dict(groups=np.array(names),request=req,omega=turn,cue=pulse,bias=bias,down_N=down,
                phases=phases,yaw0=yaw0,vy0=vy0,stop=stop,restart=restart)


def sustained(valid):
    starts = np.flatnonzero(valid)
    if len(starts)<11:
        return None
    match = np.flatnonzero(starts[10:]-starts[:-10]==10)
    return int(starts[match[0]+10]) if len(match) else None


def metrics(data):
    pose,vel,initial,first,why,warning = (data[k] for k in ('pose','vel','q0','first','reason','warning'))
    cmd,omega = data['request'],data['omega']
    n = len(first)//len(data['groups'])
    heading = np.cumsum(omega*DT,axis=0)
    co,si = np.cos(heading),np.sin(heading)
    forward = co*vel[:,:,0]+si*vel[:,:,1]
    lateral = co*vel[:,:,1]-si*vel[:,:,0]
    pathx = np.cumsum(DT*cmd*co,axis=0)+initial[None,:,0]
    pathy = np.cumsum(DT*cmd*si,axis=0)+initial[None,:,1]
    cross = -si*(pose[:,:,0]-pathx)+co*(pose[:,:,1]-pathy)
    qw,qx,qy,qz = np.moveaxis(pose[:,:,3:7],-1,0)
    yaw = np.arctan2(2*(qw*qz+qx*qy),1.-2*(qy*qy+qz*qz))
    error = np.abs(np.arctan2(np.sin(yaw-heading),np.cos(yaw-heading)))
    available = np.arange(STEPS)[:,None]<=first[None,:]
    summary = {}
    for i,group in enumerate(data['groups']):
        cases = np.arange(i*n,(i+1)*n)
        full = cases[first[cases]==STEPS]
        near = warning[:,cases][available[:,cases]]
        row = dict(n=n,finished=len(full),lost=n-len(full),falls=int(np.sum((why[cases]&1)!=0)),
                   joint=int(np.sum((why[cases]&2)!=0)),nonfinite=int(np.sum((why[cases]&4)!=0)),
                   warnings=warning_counts(near),warning_worlds=int(np.any((warning[:,cases]!=0)&available[:,cases],axis=0).sum()))
        if len(full):
            dx = pose[-1,full,0]-initial[full,0]
            dy = pose[-1,full,1]-initial[full,1]
            e = np.abs(forward[:,full]-cmd[:,full])
            row.update(mean_abs_error_m_s=float(e.mean()),after_1s_mae_m_s=float(e[50:].mean()),
                median_world_mae_m_s=float(np.median(e.mean(0))),mean_progress_m=float(dx.mean()),
                expected_m=float((cmd[:,full]*DT).sum(0).mean()),lateral_signed_m=float(dy.mean()),
                lateral_p95_m=float(np.percentile(abs(dy),95)),
                along_requested_m=float((forward[:,full]*DT).sum(0).mean()),
                heading_mae_rad=float(error[:,full].mean()),yaw_rate_mae_rad_s=float(abs(vel[:,full,5]-omega[:,full]).mean()),
                abs_lateral_speed_m_s=float(abs(lateral[:,full]).mean()),
                cross_track_p95_m=float(np.percentile(abs(cross[-1,full]),95)),
                final_xy_error_m=float(np.hypot(pose[-1,full,0]-pathx[-1,full],pose[-1,full,1]-pathy[-1,full]).mean()),
                mirror_policy_rmse=float(np.sqrt(data['mirror_mse'][:,full].mean())))
        if data['stop'][cases[0]]>=0:
            recovered,stopped,latencies,drift = 0,0,[],[]
            for case in full:
                a,b = int(data['stop'][case]),int(data['restart'][case])
                stable = sustained(np.linalg.norm(vel[a:b,case,:2],axis=1)<=.05)
                stopped += int(stable is not None)
                drift.append(float(np.linalg.norm(pose[b-1,case,:2]-pose[a-1,case,:2])))
                delay = sustained(forward[b:b+75,case]>=.8*cmd[b:b+75,case])
                progressed = forward[b:b+50,case].sum()>=.5*cmd[b:b+50,case].sum()
                if stable is not None and delay is not None and progressed:
                    recovered += 1
                    latencies.append((delay+1)*DT)
            row.update(stopped=stopped,stop_and_restart=recovered,attempts=n,
                       restart_median_s=float(np.median(latencies)) if latencies else None,
                       stopped_drift_m=float(np.mean(drift)) if drift else None)
        summary[str(group)] = row
    return summary


def run_panel(sim,actor,arm,panel,out):
    import torch
    M = matrix(panel)
    def tensor(x):
        return torch.as_tensor(x,dtype=torch.float32,device='cuda')
    sim.reset(torch.ones(sim.n,dtype=torch.bool,device='cuda'))
    q,v = sim.q,sim.v
    c = np.cos(M['yaw0']/2.)
    s = np.sin(M['yaw0']/2.)
    w,x,y,z = sim.initial[3:7]
    q[:,3:7] = tensor(np.stack([c*w-s*z,c*x-s*y,c*y+s*x,c*z+s*w],axis=1))
    v[:,1] += tensor(M['vy0'])
    q0,v0 = q.clone(),v.clone()
    phases = tensor(M['phases'])
    cmd = tensor(np.stack((M['request'],M['omega'],M['cue']),axis=2))
    bias,down = tensor(M['bias']),tensor(M['down_N'])
    ix,sign = mirror_indices('cuda')
    gyro = torch.zeros(sim.n,device='cuda')
    last = torch.zeros(sim.n,12,device='cuda')
    pose,vel,ctrl = [torch.empty(STEPS,sim.n,k,device='cuda') for k in (19,18,12)]
    first = torch.full((sim.n,),STEPS,dtype=torch.long,device='cuda')
    why = torch.zeros(sim.n,dtype=torch.int32,device='cuda')
    warnings = torch.empty(STEPS,sim.n,dtype=torch.int32,device='cuda')
    symmetry = torch.empty(STEPS,sim.n,device='cuda')
    start = time.perf_counter()
    with torch.no_grad():
        for j in range(STEPS):
            obs = observation(q[:,7:]-sim.neutral,v[:,6:],v[:,3:6],gyro,last,cmd[j],phases,arm)
            action = actor(obs).tanh()
            symmetry[j] = (actor(obs[:,ix]*sign).tanh()-action[:,ix[:12]]*sign[:12]).square().mean(1)
            _,fall,joint,bad,flags = sim.step(action,bias[j],down[j])
            gyro += DT*(v[:,5]-cmd[j,:,1])
            last.copy_(action)
            pose[j].copy_(q)
            vel[j].copy_(v)
            ctrl[j].copy_(sim.u)
            warnings[j].copy_(flags)
            phases += PHASE
            failed = fall|joint|bad
            stop = (first==STEPS)&failed
            first[stop] = j
            why[stop] = (fall.int()+2*joint.int()+4*bad.int())[stop]
            if bool(failed.any()):
                sim.reset(failed)
                gyro[failed] = 0.
                last[failed] = 0.
    sim.wp.synchronize()
    elapsed = time.perf_counter()-start
    M.update({k:x.cpu().numpy() for k,x in dict(q0=q0,v0=v0,pose=pose,vel=vel,ctrl=ctrl,warning=warnings,
                                              first=first,reason=why,mirror_mse=symmetry).items()})
    fp = out/(panel+'.npz')
    serialized = dict(M)
    if panel=='legacy':
        # E02 archives the 64 paired phases once and tiles them across 6 groups.
        serialized['phases'] = M['phases'][:64]
    np.savez_compressed(fp,**serialized,hz=50)
    summary = metrics(M)
    return dict(requested=sim.n, completed=int((M['first']==STEPS).sum()),
                physics_steps=int(np.minimum(M['first']+1,STEPS).sum()*100),
                simulated_steps_including_excluded_tail=sim.n*STEPS*100,
                summary=summary, wall_s=elapsed, artifact_sha256=sha(fp),
                matrix_sha256=digest(*(M[k] for k in ('q0','v0','request','phases','omega','down_N','bias','cue'))))


def evaluate(arm,seed,epoch,training,out):
    import torch
    from p02x.rigid_train import qualification
    cfg = check_job(arm,seed)
    pilot = seed==7324 and arm=='recover'
    check((epoch==24 if pilot else epoch in EVAL) and qualification()['passed'],'frozen evaluation gate')
    prefix = 'E09pilot' if pilot else 'E09'
    base = training/'work/p03'/f'P03-dev-{prefix}-{arm}-{seed}'
    start = read(base/'start.json')
    old = start['source_files']
    here = provenance()
    check(training.name=='MCP-RL-p03-'+old['source'][:12] and training.parent==ROOT.parent and
          bool(start.get('pilot',False))==pilot and
          start['arm']==arm and start['seed']==seed and start['driver']==sha(training/'scripts/p03/cmd_train.py')
          and all(old[k]==here[k] for k in ('common','gpu','rigid_sha')), 'training identity')
    with (base/'progress.jsonl').open('rb') as f:
        rows = [json.loads(s) for s in f if s.endswith(b'\n')]
    rec, = [r for r in rows if r['update']==epoch]
    path = base/f'update-{epoch:06d}.pt'
    check(rec['checkpoint']['sha256']==sha(path) and rec['checkpoint']['name']==path.name and
          rec['optimizer_steps']==32*epoch and rec['source']==old['source'],'checkpoint integrity')
    state = torch.load(path,map_location='cpu',weights_only=True)
    check(state['seed']==seed and state['arm']==arm and state['update']==epoch and
          state['initial_sha256']==start['initial_sha256'] and state['source_files']==old,'actor mismatch')
    meta = dict(id=out.name,arm=arm,seed=seed,pilot=pilot,checkpoint_update=epoch,checkpoint=sha(path),
                training=str(base),initial_sha256=start['initial_sha256'],schedule_sha256=start['schedule_sha256'],
                source_files=here,legacy_config=sha(PLAN/'evaluation-repair.json'),new_rule=NEW_RULE,
                at=now(),pid=os.getpid(),passed=False,updates=0,**FLAGS)
    save(out/'issued.json',meta)
    torch.set_num_threads(1)
    sim = Plant(384,cfg)
    actor = net(12)
    actor.load_state_dict(state['actor'])
    actor.eval()
    results = {}
    for panel in ('legacy','commands'):
        save(out/'status.json',dict(meta,state='evaluating',panel=panel))
        results[panel] = run_panel(sim,actor,arm,panel,out)
        save(out/(panel+'.json'),results[panel])
    result = dict(meta,ok=True,state='done',panels=results,
                  physics_steps=sum(p['physics_steps'] for p in results.values()),
                  completed=sum(p['completed'] for p in results.values()),requested=768)
    save(out/'summary.json',result)
    save(out/'status.json',result)
    print(json.dumps(result,allow_nan=False))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('arm')
    parser.add_argument('seed',type=int)
    parser.add_argument('epoch',type=int,choices=(24,*EVAL))
    parser.add_argument('--train-root',type=Path,required=True)
    args = parser.parse_args()
    check_job(args.arm,args.seed)
    check(args.epoch==24 if args.seed==7324 else args.epoch in EVAL,'wrong pilot or main checkpoint')
    out = ROOT/'work/p03'/f'P03-dev-E09eval-{args.arm}-{args.seed}-{args.epoch}'
    out.mkdir(exist_ok=False,parents=True)
    try:
        evaluate(args.arm,args.seed,args.epoch,args.train_root.resolve(),out)
    except BaseException:
        save(out/'interruption.json',dict(at=now(),error=traceback.format_exc(),passed=False,**FLAGS))
        raise
