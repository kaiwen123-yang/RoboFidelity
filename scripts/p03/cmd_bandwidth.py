"""Single E09 commands-only bandwidth replay. No optimizer or replacement of old scores."""
from pathlib import Path
import json
import os
import subprocess
import traceback
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT.parent
REV = '339f26553b459efa67700b8da4f29adf2c37d5fd'
OLD = BASE/('MCP-RL-p03-'+REV[:12])
EVAL = 'P03-dev-E09eval-track-7321-128'
JOB = 'P03-dev-E09-bandwidth-7321-128'
OUT = ROOT/'work/p03'/JOB
RAW = OLD/'work/p03'/EVAL
TRAIN = OLD/'work/p03/P03-dev-E09-track-7321'
N = 384
STEPS = 600


def check(v,msg):
    if not v:
        raise ValueError(msg)


class Recorder:
    """Observe the existing graph launches on its own stream, without extra integration."""
    def __init__(self,sim):
        import torch
        from p02x.gpu import wp, mj, XML, LEGS, support, contact_sum, ET
        self.sim,self.wp,self.count = sim,wp,0
        self.sample = {k:torch.empty((STEPS*10,N,n),device='cuda') for k,n in
                       (('qpos',19),('qvel',18),('ctrl',12),('fz',4))}
        self.warn = torch.empty(STEPS*10,N,dtype=torch.int32,device='cuda')
        # Reuse the original p02x.gpu rigid replay's read-only contact measurement.
        model = ET.parse(XML).getroot()
        model.remove(model.find('sensor'))
        m = mj.MjModel.from_xml_string(ET.tostring(model,encoding='unicode'))
        self.feet = wp.array([m.geom(name).id for name in LEGS],dtype=int)
        self.ids = wp.array(np.arange(sim.data.naconmax,dtype=np.int32),dtype=int)
        self.six = wp.zeros(sim.data.naconmax,dtype=wp.spatial_vector)
        self.f = wp.zeros((N,4),dtype=float)
        self.ft = wp.to_torch(self.f)
        self.support,self.contact_sum = support,contact_sum

    def __getattr__(self,name):
        return getattr(self.wp,name)

    def capture_launch(self,graph):
        sim,wp,i = self.sim,self.wp,self.count
        check(graph is sim.graph and i<STEPS*10,'unexpected physics advance')
        wp.capture_launch(graph)
        self.sample['qpos'][i].copy_(sim.q)
        self.sample['qvel'][i].copy_(sim.v)
        self.sample['ctrl'][i].copy_(sim.u)
        self.warn[i].copy_(sim.warning)
        self.f.zero_()
        d = sim.data
        self.support.contact_force(sim.model,d,self.ids,True,self.six)
        wp.launch(self.contact_sum,dim=d.naconmax,inputs=[d.contact.geom,d.contact.worldid,d.nacon,
                  self.feet,self.six,self.f])
        self.sample['fz'][i].copy_(self.ft)
        self.count += 1

    def arrays(self):
        self.wp.synchronize()
        check(self.count==6000,'truncated instrumentation')
        return dict({k:v.cpu().numpy() for k,v in self.sample.items()},warning=self.warn.cpu().numpy())


def difference(a,b):
    check(a.shape==b.shape,'array shape mismatch')
    exact = a.dtype==b.dtype and a.tobytes()==b.tobytes()
    same = np.equal(a,b)
    out = dict(bitwise=exact, numeric=np.array_equal(a,b),elements=a.size,
               unequal=int(a.size-same.sum()),shape=list(a.shape))
    if not np.all(same):
        out['first_index'] = [int(i) for i in np.unravel_index(int(np.argmin(same)),same.shape)]
        if a.dtype.kind in 'iufb':
            delta = np.abs(a.astype(float)-b.astype(float))
            out.update(nonfinite=int((~np.isfinite(delta)).sum()),max_abs=float(delta[np.isfinite(delta)].max(initial=0.)))
    return out


def quant(x):
    x = np.asarray(x,dtype=float).ravel()
    x = x[np.isfinite(x)]
    return dict(n=len(x),mean=float(x.mean()),p50=float(np.median(x)),p95=float(np.percentile(x,95))) if len(x) else None


def corr(x,y):
    x,y = x.ravel(),y.ravel()
    if len(x)<2 or not np.isfinite(x).all() or not np.isfinite(y).all() or min(np.std(x),np.std(y))<1.e-12:
        return None
    return float(np.corrcoef(x,y)[0,1])


def diagnostic(old,new,samples):
    # b is the index of the restart action. The previous decision ends
    # exactly at release. Its 11 endpoints span 200 ms = 101 samples at 500 Hz.
    ids = np.flatnonzero(old['stop']>=0)
    check(len(ids)==320 and np.array_equal(old['stop'],new['stop']) and
          np.array_equal(old['restart'],new['restart']),'wrong stopping population')
    b = old['restart'][ids]
    check(np.all(b-old['stop'][ids]>=11),'short interval')
    tm = b[:,None]*10-101+np.arange(101)
    sub = {k:v[tm,ids[:,None]] for k,v in samples.items()}
    full = (old['first'][ids]==600)&(new['first'][ids]==600)
    v,p,u = sub['qvel'],sub['qpos'],sub['ctrl']
    check(np.isfinite(v[full]).all() and np.isfinite(p[full]).all() and np.isfinite(sub['fz'][full]).all(),
          'nonfinite completed telemetry')
    speed = np.linalg.norm(v[:,:,:2],axis=2)
    end = b[:,None]-11+np.arange(11)
    source = np.linalg.norm(old['vel'][end,ids[:,None],:2],axis=2)
    check(np.array_equal(speed[:,::10],np.linalg.norm(new['vel'][end,ids[:,None],:2],axis=2),equal_nan=True),
          'logged replay mismatches evaluation endpoints')
    ss = speed[:,1:].reshape(320,10,10)
    fz = sub['fz'][:,1:].reshape(320,10,10,4)
    joints = v[:,1:,6:].reshape(320,10,10,12)
    control_change = np.diff(u,axis=1).reshape(320,10,10,12)
    hold_error = np.abs(control_change[:,:,1:]).max(axis=(1,2,3))
    check(np.all(hold_error[full]==0.),'mid-decision control change')
    edge = np.linalg.norm(control_change[:,:,0],axis=2)
    change = np.linalg.norm(np.diff(v[:,:,:2],axis=1),axis=2).reshape(320,10,10)
    joint_change = np.sqrt(np.mean(np.diff(v[:,:,6:],axis=1)**2,axis=2)).reshape(320,10,10)
    force_change = np.diff(sub['fz'].sum(2),axis=1).reshape(320,10,10)
    delta = np.diff(p[:,::10,:2].astype(float),axis=1)
    increment = np.linalg.norm(delta,axis=2)
    displacement = np.linalg.norm(p[:,-1,:2]-p[:,0,:2],axis=1)
    fine_path = np.linalg.norm(np.diff(p[:,:,:2],axis=1),axis=2).sum(1)
    passing = (ss<=.05).all(axis=1)
    orig = (source<=.05).all(1)&(old['first'][ids]==600)
    endpoint = (speed[:,::10]<=.05).all(1)&(new['first'][ids]==600)
    dense = (speed<=.05).all(1)&full
    check(not np.any(dense & ~endpoint),'dense or endpoint clock misaligned')
    grouped = {}
    for name,mask in [('all',full),('endpoint_pass',full&endpoint),('endpoint_fail',full&~endpoint)]:
        m = int(mask.sum())
        if not m:
            grouped[name] = dict(n=0)
            continue
        metrics = dict(n=m,endpoint_pass=int(endpoint[mask].sum()),dense_pass=int(dense[mask].sum()),
            phases_with_any_exceed_per_case=quant((~passing[mask]).sum(1)),
            mean_displacement_speed=quant(displacement[mask]/.2),net_m=quant(displacement[mask]),
            path500_m=quant(fine_path[mask]),path50_m=quant(increment[mask].sum(1)),
            ten_adjacent_20ms_speed=[quant(increment[mask,i]/.02) for i in range(10)],
            all_ten_chord_speeds_le_005=int((increment[mask].max(1)<=.001).sum()),
            per_hold_speed_ripple=quant(np.ptp(ss[mask],axis=2)),peak_speed=quant(speed[mask].max(1)),
            warning_worlds=int(np.any(sub['warning'][mask]!=0,axis=1).sum()),phase=[])
        for j in range(10):
            z = ss[mask,:,j]
            metrics['phase'].append(dict(ms=(j+1)*2,windows=m,observations=10*m,
                cases_any_over=int((z>.05).any(1).sum()),samples_over=int((z>.05).sum()),
                speed=quant(z),planar_delta_v=quant(change[mask,:,j]),
                joint_rms=quant(np.sqrt(np.mean(joints[mask,:,j,:]**2,axis=-1))),
                joint_delta_rms=quant(joint_change[mask,:,j]),sum_fz_N=quant(fz[mask,:,j,:].sum(-1)),
                support_count_ge1N=quant((fz[mask,:,j,:]>=1.).sum(-1)),
                corr_edge_delta_v=corr(edge[mask],change[mask,:,j]),
                corr_edge_joint_delta=corr(edge[mask],joint_change[mask,:,j]),
                corr_edge_abs_delta_fz=corr(edge[mask],np.abs(force_change[mask,:,j]))))
        grouped[name] = metrics
    stats = dict(scheduled=len(ids),original_full=int((old['first'][ids]==600).sum()),
                 replay_full=int((new['first'][ids]==600).sum()),common=int(full.sum()),
                 original_pass=int(orig.sum()),replay_pass=int(endpoint.sum()),
                 dense_pass_common=int(dense.sum()),endpoint_pass_dense_fail=int((endpoint&~dense&full).sum()),
                 gate_disagreements=int((orig!=endpoint).sum()),groups=grouped)
    arrays = dict(world=ids,release=b,common=full,source_speed=source,speed=speed,endpoint=endpoint,
                  original=orig,dense=dense,phase_pass_10=passing,xy_increments_m=delta,
                  displacement=displacement,path500_m=fine_path,ctrl_edge=control_change[:,:,0],
                  edge_norm=edge,planar_delta_v=change,joint_delta_rms=joint_change,
                  delta_fz=force_change,warning=sub['warning'])
    return stats,arrays


def run():
    from p03 import cmd_eval as ev
    from p03 import cmd_common as common
    from p03 import cmd_post as post
    from p02x.rigid_train import qualification
    import torch
    check(os.getenv('CODEX_HOOK')=='0' and os.getenv('W61_SLOTS'),'W61 lease required')
    cfg = common.check_job('track',7321)
    check(qualification()['passed'],'original rigid qualification')
    receipt = post.read(RAW/'summary.json')
    ticket = post.read(BASE/'MCP-RL-w61-joint/work/w61/pool/jobs'/(EVAL+'.json'))
    source = RAW/'commands.npz'
    ck = TRAIN/'update-000128.pt'
    expected = receipt['panels']['commands']
    check(ticket['job']==EVAL and ticket['state']=='ended' and ticket['exit_code']==0 and
          ticket['runtime']==str(OLD) and receipt['ok'] and receipt['id']==EVAL and
          receipt['source_files']['source']==REV and receipt['checkpoint']==post.sha(ck) and
          post.sha(source)==expected['artifact_sha256'],'old terminal receipt')
    for name in ('cmd_eval.py','cmd_common.py'):
        check(post.sha(ROOT/'scripts/p03'/name)==post.sha(OLD/'scripts/p03'/name),'frozen evaluation changed')
    check(post.sha(ROOT/'scripts/p02x/gpu.py')==receipt['source_files']['gpu'],'GPU source')
    saved = torch.load(ck,map_location='cpu',weights_only=True)
    check(saved['seed']==7321 and saved['arm']=='track' and saved['update']==128 and
          saved['source_files']==receipt['source_files'],'fixed checkpoint')
    with np.load(source,allow_pickle=False) as z:
        old = {k:z[k] for k in z.files}
    check(all(np.array_equal(v,old[k]) for k,v in ev.matrix('commands').items()),'input matrix')
    meta = dict(id=JOB,prior=EVAL,checkpoint=receipt['checkpoint'],source_commands=expected['artifact_sha256'],
          source=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),updates=0,passed=False,
          design='Commands-only single replay after full reset. No legacy rollout or adaptive rerun.',
          clocks='500 Hz end samples after each 10 native steps. Contact force belongs to last force evaluation 0.2 ms earlier. '
                 'Warnings are cumulative bits since decision start. 11 original endpoints vs 101 dense samples. '
                 'Each phase compares ten equal-length observations, including +20ms. The extra starting endpoint is in both formal windows.',
          interpretation='Recorded lateral/forward speed ripple is observational. No changed acceptance threshold or action effect.',
          **post.FLAGS)
    OUT.mkdir(parents=True,exist_ok=False)
    common.save(OUT/'issued.json',meta)
    torch.set_num_threads(1)
    sim = common.Plant(N,cfg)
    actor = common.net(12)
    actor.load_state_dict(saved['actor'])
    actor.eval()
    recorder = Recorder(sim)
    sim.wp = recorder
    # run_panel resets every world, reinitializes q, v, phase, prior action
    # and gyro integral. The recorder delegates to the actual ten-step graph.
    panel = ev.run_panel(sim,actor,'track','commands',OUT)
    samples = recorder.arrays()
    np.savez_compressed(OUT/'native500.npz',**samples,dt=.002)
    with np.load(OUT/'commands.npz',allow_pickle=False) as z:
        new = {k:z[k] for k in z.files}
    check(set(old)==set(new),'panel schema')
    compared = {k:difference(old[k],new[k]) for k in sorted(old)}
    alignment = {key:difference(samples[k][9::10],new[key]) for k,key in
                 [('qpos','pose'),('qvel','vel'),('ctrl','ctrl'),('warning','warning')]}
    check(all(r['bitwise'] for r in alignment.values()), 'recorder alignment')
    stats,rows = diagnostic(old,new,samples)
    np.savez_compressed(OUT/'tail200.npz',**rows)
    controls = {}
    for label,x in [('original',old),('replayed',new)]:
        trial = post.derive(x)
        controls[label] = post.report(trial,np.ones(N,bool))['counts']
    check(controls['original']['settled']==stats['original_pass'] and
          controls['replayed']['settled']==stats['replay_pass'],'E09 gate parity')
    exact = all(r['bitwise'] for r in compared.values())
    result = dict(meta,ok=True,exact=exact,eligible_same_trace=exact,comparisons=compared,alignment=alignment,
         commands_matrix_equal=expected['matrix_sha256']==panel['matrix_sha256'],prior_limits=controls,
         stop=stats,requested=N,completed=panel['completed'],physics_steps=panel['physics_steps'],
         simulated_steps_including_excluded_tail=N*STEPS*100,
         files={name:post.sha(OUT/name) for name in ('commands.npz','native500.npz','tail200.npz')})
    common.save(OUT/'summary.json',result)
    print(json.dumps(dict(ok=True,exact=exact,stop=stats['scheduled'],dense=stats['dense_pass_common']),allow_nan=False))


if __name__=='__main__':
    try:
        run()
    except BaseException:
        if OUT.exists() and not (OUT/'interruption.json').exists() and not (OUT/'summary.json').exists():
            with (OUT/'interruption.json').open('x') as f:
                json.dump(dict(error=traceback.format_exc()),f)
        raise
