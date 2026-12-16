"""P04 E12. Frozen 512-update checkpoints on matched E09 commands panels."""
import os
import sys
import traceback
import types
from pathlib import Path

import numpy as np

from p02x.resident import ROOT, FLAGS, read
from p02x.ladder import sha
from p02x.storage import check, now
from p03 import cmd_eval as legacy
from p03.cmd_common import digest, observation, provenance, save, net
from p03.cmd_post import POOL
from p04 import e12_train as train

PANELS = ('now','lag30','straight')
OUT = ROOT/'work/p04'
PRIOR = 'P03-dev-E11-identity-7321-512'
NOW_HASH = 'af203ed1ed877a450510f9926897603ae85f1204a80b83e0033002e5384e1d8c'
PLAN = dict(
    now='Original E09 commands. Start the second, opposite turn at release for 145 decisions.',
    lag30='Same duration and signed rate, start 30 decisions (600 ms) after release.',
    straight='Remove only the second turn in the 320 stop cases. Preserve the pre-stop turn.',
    denominator='384 cases per panel. The 64 no-stop cases keep their original schedule and are repeated controls.',
    clocks='600 decisions, 50 Hz policy, 5000 Hz rigid plant, 500 Hz contacts and actuator force.',
    caveat='Timing alone is matched to the train delay. Train turn duration is 115, not 145. '
           'World indexes pair commands and initial states, not subsequent floating-point trajectories.')


def key(arm,seed,panel):
    return f'P04-dev-E12eval-{arm}-{seed}-{panel}'


def closed(name):
    """Resolve actual frozen runtime, disallow duplicate-search fallback."""
    lease_path = POOL/(name+'.json')
    lease = read(lease_path)
    check(lease['state']=='ended' and lease['exit_code']==0 and lease['job']==name, 'unfinished '+name)
    root = Path(lease['runtime'])
    stage = 'p04' if name.startswith('P04-') else 'p03'
    check(root.parent==ROOT.parent and root.name.startswith('MCP-RL-'+stage+'-'), 'runtime mismatch')
    return root/'work'/stage/name


def schedule(panel):
    check(panel in PANELS,'unknown timing')
    x = legacy.matrix('commands')
    ids = np.flatnonzero(x['restart']>=0)
    check(len(ids)==320 and np.all(x['stop'][ids]>=0), 'stop cardinality')
    if panel=='now':
        return x
    for j in ids:
        b = int(x['restart'][j])
        rate = x['omega'][b,j]
        check(rate!=0 and b+175<=600 and np.all(x['omega'][b:b+145,j]==rate)
              and not x['omega'][b+145:,j].any(), 'turn protocol drift')
        x['omega'][b:,j] = 0.
        if panel=='lag30':
            x['omega'][b+30:b+175,j] = rate
    return x


def verify_matrix(x,panel):
    expected = schedule(panel)
    check(all(np.array_equal(x[k],v) for k,v in expected.items()),'applied schedule drift')
    # Restore only the reference turn column for an exact check against
    # the original matrix, including all actual starting q and v values.
    ref = legacy.matrix('commands')
    check(digest(x['q0'],x['v0'],x['request'],x['phases'],ref['omega'],
                 x['down_N'],x['bias'],x['cue'])==NOW_HASH,'initial conditions drift')
    return digest(*(x[k] for k in ('q0','v0','request','phases','omega','down_N','bias','cue')))


def checkpoint(arm,seed):
    old = (arm,seed)==('keep_raw',7321)
    prior = train.baseline()
    src = closed(train.BASE_ID if old else train.key(arm,seed))
    r = read(src/'receipt.json')
    s = read(src/'start.json')
    arm_file = 'track' if old else arm
    driver = ROOT/'scripts/p03/cmd_train.py' if old else Path(train.__file__)
    path = src/'update-000512.pt'
    check(r['training_complete'] and r['update']==512 and r['optimizer_steps']==16384
          and r['physics_steps']==838860800 and r['policy_decisions']==8388608
          and s['optimizer_start']==0 and s['arm']==arm_file and s['seed']==seed
          and s['driver']==sha(driver) and s['id']==r['id']==src.name
          and s['source_files']['source']==r['source'] and src.parents[2].name.endswith(r['source'][:12])
          and r['checkpoint']['sha256']==sha(path),'training provenance')
    here = provenance()
    check(all(s['source_files'][k]==here[k] for k in ('common','gpu','rigid_sha')),'plant mismatch')
    if seed==7321:
        check(all(r[k]==prior[k] for k in ('initial_sha256','schedule_sha256')),'training pair')
    return path,dict(training=src.name,training_sha256=sha(src/'receipt.json'),
        checkpoint=r['checkpoint']['sha256'],checkpoint_arm=arm_file,training_driver=s['driver'],
        initial_sha256=r['initial_sha256'],schedule_sha256=r['schedule_sha256'],
        source_files=here,source=here['source'],train_source=s['source_files'])


def reuse(out,meta):
    src = closed(PRIOR)
    s = read(src/'summary.json')
    # Frozen hashes from cbd395d8:results/terrain_memory/p03/resume/hold/E11-identity-7321-512.json.
    native = '646305bcd898b9f1916ebb35c17356c4bd29253bf81b71d380630d2cf51d807b'
    commands = 'e649ca0d43767cdd4cd7b0af3f203c0b14f4054d1473c645a48036ee431e853a'
    check(s['id']==PRIOR and s['checkpoint']==meta['checkpoint']==train.BASE_SHA
          and s['native_sha']==native==sha(src/'native500.npz')
          and s['metrics']['artifact_sha256']==commands==sha(src/'commands.npz')
          and s['metrics']['matrix_sha256']==NOW_HASH and s['total_native_steps']==23040000,
          'existing identity provenance')
    with np.load(src/'commands.npz') as z:
        check(verify_matrix(z,'now')==NOW_HASH,'identity panel')
    return dict(meta,ok=True,reused=PRIOR,recordings=str(src),original_summary_sha256=sha(src/'summary.json'),
                requested=384,completed=s['completed'],metrics=s['metrics'],native_sha=s['native_sha'],
                retained_source_physics=s['physics_steps'],physics_steps=0,new_native_steps=0)


def simulate(arm,panel,cfg,path,out,meta):
    import torch
    from p02x.rigid_train import qualification
    from p03.e11_run import Drive
    check(qualification()['passed'],'rigid prerequisite')
    torch.set_num_threads(1)
    state = torch.load(path,map_location='cpu',weights_only=True)
    check(state['arm']==meta['checkpoint_arm'] and state['seed']==meta['seed']
          and state['update']==512 and state['source_files']==meta['train_source']
          and all(state[k]==meta[k] for k in ('initial_sha256','schedule_sha256')), 'actor drift')
    sim = Drive(384,cfg)
    actor = net(12)
    actor.load_state_dict(state['actor'])
    actor.eval()
    sim.attach('identity')
    previous = sim.v[:,3:6].clone()
    seen = torch.empty(600,384,15,device='cuda')
    ticks = 0
    original_reset = sim.reset

    def reset(mask):
        original_reset(mask)
        previous[mask] = sim.v[mask,3:6]

    def observe(qj,vj,current,err,last,cmd,phase,unused):
        nonlocal ticks
        g,feedback = train.channels(arm,current,previous,last)
        x = observation(qj,vj,g,err,feedback,cmd,phase,'track')
        previous.copy_(current)
        seen[ticks,:,:3].copy_(x[:,24:27])
        seen[ticks,:,3:].copy_(x[:,28:40])
        ticks += 1
        return x

    sim.reset = reset
    # Isolated function namespace. No writes to P03 modules, no change to
    # physics, command or recording order, one physical run per ticket.
    run = types.FunctionType(legacy.run_panel.__code__,
          dict(vars(legacy),matrix=lambda _:schedule(panel),observation=observe))
    report = run(sim,actor,'track','commands',out)
    check(ticks==600,'decision count')
    signals = sim.wp.arrays()
    raw = sim.wp.requests.cpu().numpy()
    with np.load(out/'commands.npz') as z:
        x = dict(z)
    check(verify_matrix(x,panel)==report['matrix_sha256'],'matrix hash')
    check(all(np.array_equal(signals[k][9::10],x[a],equal_nan=True)
              for k,a in [('qpos','pose'),('qvel','vel'),('ctrl','ctrl'),('warning','warning')]),
          '500 Hz clock drift')
    live = np.arange(600)[:,None]<=x['first'][None,:]
    gyro = np.concatenate((x['v0'][None,:,3:6],x['vel'][:-1,:,3:6]))
    if arm.endswith('_avg'):
        gyro = .5*(gyro+np.concatenate((gyro[:1],gyro[:-1])))
    feedback = np.zeros_like(raw)
    if arm.startswith('keep_'):
        feedback[1:] = raw[:-1]
    trace = seen.cpu().numpy()
    check(np.array_equal(trace[:,:,:3][live],gyro[live]) and
          np.array_equal(trace[:,:,3:][live],feedback[live]),'observation mismatch')
    u = signals['ctrl'].reshape(600,10,384,12)
    desired = sim.neutral.cpu().numpy()+np.asarray(cfg['action_scale'],np.float32)*raw
    desired[:,:,::3] += x['bias'].astype(np.float32)[:,:,None]
    clipped = np.clip(desired,sim.lo.cpu().numpy(),sim.hi.cpu().numpy())
    error = float(np.max(np.abs(clipped[live]-x['ctrl'][live])))
    check(error<3.e-5 and all(np.array_equal(u[:,j][live],u[:,9][live]) for j in range(9)),
          'held target mismatch')
    np.savez_compressed(out/'native500.npz',**signals,normalized_actor=raw,dt=.002,
                        gyro_and_feedback=trace)
    return dict(meta,ok=True,reused=None,recordings=str(out),requested=384,completed=report['completed'],
                metrics=report,native_sha=sha(out/'native500.npz'),obs_verified=int(live.sum()),
                clipped_joints=int((desired[live]!=clipped[live]).sum()),max_target_error_rad=error,
                physics_steps=report['physics_steps'],new_native_steps=23040000)


def evaluate(arm,seed,panel):
    check(panel in PANELS,'timing panel')
    cfg = train.config(arm,seed)
    out = OUT/key(arm,seed,panel)
    out.mkdir(parents=True,exist_ok=False)
    try:
        path,origin = checkpoint(arm,seed)
        meta = dict(id=out.name,arm=arm,seed=seed,panel=panel,at=now(),pid=os.getpid(),
                    driver=sha(Path(__file__)),plan=PLAN,protocol=train.PROTOCOL,passed=False,
                    updates=0,**origin,**FLAGS)
        save(out/'issued.json',meta)
        if (arm,seed,panel)==('keep_raw',7321,'now'):
            row = reuse(out,meta)
        else:
            row = simulate(arm,panel,cfg,path,out,meta)
        save(out/'summary.json',row)
        print(out.name,row['completed'],row['new_native_steps'],flush=True)
    except BaseException:
        save(out/'interruption.json',dict(at=now(),error=traceback.format_exc(),passed=False,**FLAGS))
        raise


if __name__=='__main__':
    evaluate(sys.argv[1],int(sys.argv[2]),sys.argv[3])
