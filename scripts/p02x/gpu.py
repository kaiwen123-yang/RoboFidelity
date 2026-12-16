"""P02 native-reference and batched Go2. Integrator, actuator gains and clocks come from the frozen XML."""
import os, json, hashlib, sys, time
from pathlib import Path
import numpy as np
from .resident import ROOT,OLD,DATA,read,put,head
from .storage import check
from .ladder import sha
XML=ROOT.parent/'MCP-RL-w59/outputs/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w59-b3-a-original-e30-a01/model/G1-project-go2.xml'
REF=OLD/'work/w63/jobs/p01-v1-m630801-s63091-A/support/trajectory.npz'
LEGS=['FL','FR','RL','RR']
def inputs():
    with np.load(REF,allow_pickle=False) as a:
        x=a['control'][:1000]
    check(np.allclose(x[:,0],np.arange(1000)*.002,atol=2.e-7) and not x[:,106:110].any(),'rigid input')
    return x[0,1:38].copy(),x[:,38:50].copy()

def cpu():
    import mujoco as mj
    x,u=inputs()
    m=mj.MjModel.from_xml_path(str(XML))
    feet=[m.geom(l).id for l in LEGS]
    check(m.opt.timestep==.0002 and np.all(m.geom_size[feet,0]==.022),'geometry')
    def trial():
        d=mj.MjData(m);mj.mj_resetDataKeyframe(m,d,m.key('home').id)
        d.qpos[:]=x[:19];d.qvel[:]=x[19:]
        poses=[];force=[]
        for target in u:
            d.ctrl[:]=target
            for _ in range(10):
                mj.mj_step(m,d)
                f=np.zeros(4)
                for j,c in enumerate(d.contact):
                    a,b=int(c.geom1),int(c.geom2)
                    if a not in feet and b not in feet: continue
                    out=np.zeros(6); mj.mj_contactForce(m,d,j,out)
                    f[feet.index(b if b in feet else a)]+=(out[:3]@c.frame.reshape(3,3))[2]*(1 if b in feet else -1)
                force.append(f)
            poses.append(d.qpos.copy())
        return np.array(poses),np.array(force)
    q,f=trial(); q2,f2=trial()
    floor=bool(np.array_equal(q,q2) and np.array_equal(f,f2))
    path=DATA/'artifacts/L6_cpu';path.mkdir(exist_ok=False,parents=True)
    np.savez_compressed(path/'native.npz',x=x,u=u,q=q,f=f)
    return dict(ok=True,passed=floor,native_sha256=sha(path/'native.npz'),input_sha256=sha(REF),
        xml_sha256=sha(XML),mujoco=mj.__version__,physics_steps=20000,cpu_repeats=2,
        command_sha256=hashlib.sha256(u.tobytes()).hexdigest(),radius_m=.022,leg_order=LEGS,
        initial_state_sha256=hashlib.sha256(x.tobytes()).hexdigest(),floor_max_m=float(abs(q2[:,:3]-q[:,:3]).max()))

if __name__=='__main__' and sys.argv[1]=='cpu':
    print(json.dumps(cpu()));sys.exit(0)

import warp as wp
wp.config.log_level=wp.LOG_WARNING
# The previous W41 environment supplies only MuJoCo 4 and MJWarp. Use the isolated
# Warp 1.20 wheel with that binding. Native reference uses D57 MuJoCo 3.2.3.
sys.path.insert(0,str(ROOT.parent/'MCP-RL/work/envs/w41-mjwarp/lib/python3.12/site-packages'))
import mujoco as mj
import mujoco_warp as mw
from mujoco_warp._src import support
import xml.etree.ElementTree as ET

@wp.kernel
def contact_sum(ids: wp.array(dtype=wp.vec2i), worlds: wp.array(dtype=int), n: wp.array(dtype=int),
                feet: wp.array(dtype=int), forces: wp.array(dtype=wp.spatial_vector), out: wp.array2d(dtype=float)):
    j=wp.tid()
    if j>=n[0]:return
    for k in range(4):
        if ids[j][1]==feet[k]: wp.atomic_add(out,worlds[j],k,forces[j][2])
        if ids[j][0]==feet[k]: wp.atomic_add(out,worlds[j],k,-forces[j][2])

@wp.kernel
def clear_soft(ids: wp.array(dtype=wp.vec2i),n: wp.array(dtype=int), feet: wp.array(dtype=int),
               dist: wp.array(dtype=float), floor: int):
    j=wp.tid()
    if j>=n[0]:return
    for k in range(4):
        if (ids[j][0]==feet[k] and ids[j][1]==floor) or (ids[j][1]==feet[k] and ids[j][0]==floor):
            dist[j]=1.e10

@wp.kernel
def exchange(pos: wp.array2d(dtype=wp.vec3),feet: wp.array(dtype=int),state:wp.array2d(dtype=float),
             velocity:wp.array2d(dtype=float),body:wp.array(dtype=int),parent:wp.array(dtype=int),
             root:wp.array(dtype=int),dofbody:wp.array(dtype=int),ancestor:wp.array2d(dtype=int),
             com:wp.array2d(dtype=wp.vec3),cdof:wp.array2d(dtype=wp.spatial_vector),
             applied:wp.array2d(dtype=float), reaction:wp.array2d(dtype=wp.vec3),
             previous:wp.array2d(dtype=float), terrain_k:float, floor:float, enabled:int):
    w=wp.tid()
    # Sequential updates within one world, independent worlds on the GPU. No
    # two feet write concurrently. Soil transport persists between feedback steps.
    for k in range(4):
        g=feet[k]
        x=pos[w,g]-wp.vec3(0.,0.,.022)
        ix=int(wp.floor((x[0]+.8)/.02))
        iy=int(wp.floor((x[1]+.48)/.02))
        if ix>0 and ix<198 and iy>0 and iy<47 and k<enabled:
            cell=ix*48+iy
            h=state[w,cell]
            z=wp.max(floor-x[2]-h,0.)
            v=wp.vec3(0.)
            for j in range(18):
                jac,rot=support.jac_dof(parent,root,dofbody,ancestor,com,cdof,x,body[g],j,w)
                v+=jac*velocity[w,j]
            normal=float(0.)
            if z>0.:normal=wp.max(0.,terrain_k*z-25.*v[2])
            f=wp.vec3(-.45*normal*v[0]/wp.sqrt(v[0]*v[0]+v[1]*v[1]+.0001),
                      -.45*normal*v[1]/wp.sqrt(v[0]*v[0]+v[1]*v[1]+.0001),normal)
            reaction[w,k]=-f
            for j in range(18):
                jac,rot=support.jac_dof(parent,root,dofbody,ancestor,com,cdof,x,body[g],j,w)
                applied[w,j]+=wp.dot(jac,f)
            inc=wp.max(0.,z-previous[w,k])*.08
            previous[w,k]=z
            state[w,cell]+=inc
            for b in range(4):
                offset=wp.vec4i(-1,1,-48,48)
                state[w,cell+offset[b]]-=.05*inc

@wp.kernel
def feedback(q:wp.array2d(dtype=float),v:wp.array2d(dtype=float),ref:wp.array2d(dtype=float),
             ctrl:wp.array2d(dtype=float),limits:wp.array(dtype=wp.vec2)):
    i,j=wp.tid()
    ctrl[i,j]=wp.clamp(ref[i,j]+.05*(ref[i,j]-q[i,j+7])-.002*v[i,j+6],limits[j][0],limits[j][1])

def make(n,x,soft=0):
    wp.init();wp.set_device('cuda:0')
    doc=ET.parse(XML);root=doc.getroot()
    root.remove(root.find('sensor')) # user cost sensors have no dynamics
    m=mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
    model=mw.put_model(m);model.opt.tolerance.fill_(float(m.opt.tolerance))
    d=mw.make_data(m,nworld=n,nconmax=32,njmax=160)
    feet=wp.array([m.geom(k).id for k in LEGS],dtype=int)
    h=wp.zeros((n,200*48),dtype=float);prev=wp.zeros((n,4),dtype=float)
    reaction=wp.zeros((n,4),dtype=wp.vec3)
    if soft:
        def filter_(wm,a):
            wp.launch(clear_soft,dim=a.naconmax,inputs=[a.contact.geom,a.nacon,feet,a.contact.dist,m.geom('floor').id])
        def passive(wm,a):
            wp.launch(exchange,dim=n,inputs=[a.geom_xpos,feet,h,a.qvel,wm.geom_bodyid,wm.body_parentid,
               wm.body_rootid,wm.dof_bodyid,wm.body_isdofancestor,a.subtree_com,a.cdof,a.qfrc_passive,
               reaction,prev,20000.,float(m.geom_pos[m.geom('floor').id,2]),soft])
        model.callback.contactfilter=filter_;model.callback.passive=passive
    seedq=wp.array(np.tile(x[:19],(n,1)),dtype=float);seedv=wp.array(np.tile(x[19:],(n,1)),dtype=float)
    def reset():
        mw.reset_data(model,d)
        wp.copy(d.qpos,seedq);wp.copy(d.qvel,seedv)
        h.zero_();prev.zero_();reaction.zero_()
    reset()
    return m,model,d,feet,h,prev,reaction,reset

def score(q,f,cpuq,cpuf):
    a=np.linalg.norm(q[:,:3]-cpuq[:,:3],axis=1)
    angle=np.degrees(2*np.arccos(np.clip(abs(np.sum(q[:,3:7]*cpuq[:,3:7],axis=1))/
            (np.linalg.norm(q[:,3:7],axis=1)*np.linalg.norm(cpuq[:,3:7],axis=1)),0.,1.)))
    errors=[]; lost=0
    for i in range(4):
        def edges(v): return np.flatnonzero(np.diff(np.r_[False,v>=1.].astype(int))!=0)
        x,y=edges(f[:,i]),edges(cpuf[:,i])
        if len(x)!=len(y):lost+=abs(len(x)-len(y))
        else:errors.extend(abs(x-y)*.2)
    jt=cpuf.sum(0)*.0002
    du=abs(f.sum(0)*.0002-jt)
    ratios=du/np.maximum(abs(jt),1.e-12)
    pos=float(1000*np.sqrt(np.mean(a*a)));att=float(np.sqrt(np.mean(angle**2)))
    clk=float(np.percentile(errors,95)) if errors else None
    return dict(position_rms_mm=pos,orientation_rms_deg=att,impulse_abs_Ns=du.tolist(),impulse_relative=ratios.tolist(),
        missing_transitions=int(lost),event_p95_ms=clk,reference_impulse_Ns=jt.tolist(),
        matched=bool(not lost and clk is not None and clk<=10 and pos<=10 and att<=1 and ratios.max()<=.05))

def replay(pilot=False):
    x,u=inputs()
    n=2
    m,model,d,feet,h,prev,reaction,reset=make(n,x)
    force=wp.zeros((n,4),dtype=float); ids=wp.array(np.arange(d.naconmax,dtype=np.int32),dtype=int)
    six=wp.zeros(d.naconmax,dtype=wp.spatial_vector)
    def step():
        mw.step(model,d)
        force.zero_()
        support.contact_force(model,d,ids,True,six)
        wp.launch(contact_sum,dim=d.naconmax,inputs=[d.contact.geom,d.contact.worldid,d.nacon,feet,six,force])
    step();wp.synchronize()
    with wp.ScopedCapture() as capture:step()
    reset();wp.synchronize()
    poses=[];forces=[]
    for row in u[:5 if pilot else 1000]:
        wp.copy(d.ctrl,wp.array(np.tile(row,(n,1)),dtype=float))
        for _ in range(10):
            wp.capture_launch(capture.graph)
            forces.append(force.numpy()[0].copy())
        poses.append(d.qpos.numpy()[0].copy())
    q=np.array(poses);f=np.array(forces)
    q1=d.qpos.numpy()[1].copy()
    mw.reset_data(model,d,wp.array(np.array([True,False]),dtype=bool))
    iso=bool(np.array_equal(d.qpos.numpy()[1],q1))
    if pilot:return dict(ok=True,steps=len(f),reset_isolated=iso,foot_N=f[-1].tolist(),q=q[-1,:3].tolist())
    native=read(DATA/'L6_cpu.json'); ref=DATA/'artifacts/L6_cpu/native.npz'
    check(sha(ref)==native['native_sha256'] and sha(XML)==native['xml_sha256'] and
        hashlib.sha256(u.tobytes()).hexdigest()==native['command_sha256'],'paired commands')
    with np.load(ref) as refdata: metrics=score(q,f,refdata['q'],refdata['f'])
    path=DATA/'artifacts/L6_replay';path.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(path/'warp.npz',q=q,f=f)
    limits=m.jnt_range[m.actuator_trnid[:,0]]
    violations=int(np.any((q[:,7:]<limits[:,0])|(q[:,7:]>limits[:,1]),axis=1).sum())
    return dict(ok=True,passed=iso and metrics['matched'] and not violations,physical_s=2,physics_steps=20000,
                reset_isolated=iso,violations=violations,leg_order=LEGS,command_sha256=native['command_sha256'],
                warp=wp.__version__,mujoco=mj.__version__,**metrics)


def throughput(n=512,steps=100,enabled=4):
    x,u=inputs()
    m,model,d,feet,h,previous,reaction,reset=make(n,x,enabled)
    ref=wp.array(np.tile(u[0],(n,1)),dtype=float)
    limits=wp.array(m.actuator_ctrlrange.copy(),dtype=wp.vec2)
    def one():
        wp.launch(feedback,dim=(n,12),inputs=[d.qpos,d.qvel,ref,d.ctrl,limits])
        for _ in range(10):mw.step(model,d)
    one();wp.synchronize()
    with wp.ScopedCapture() as cap:one()
    reset()
    for _ in range(4):wp.capture_launch(cap.graph)
    wp.synchronize();reset();wp.synchronize()
    start=time.perf_counter()
    for k in range(steps):
        if k and k%50==0:reset()
        wp.capture_launch(cap.graph)
    wp.synchronize();elapsed=time.perf_counter()-start
    q=d.qpos.numpy();s=h.numpy();other=q[1:].copy()
    mask=wp.array(np.arange(n)==0,dtype=bool)
    mw.reset_data(model,d,mask)
    h[0:1].zero_();previous[0:1].zero_();reaction[0:1].zero_();wp.synchronize()
    isolated=bool(np.array_equal(other,d.qpos.numpy()[1:]) and not h.numpy()[0].any() and np.array_equal(s[1:],h.numpy()[1:]))
    rate=steps*n/elapsed
    return dict(ok=True,passed=bool(isolated and np.isfinite(q).all() and np.any(s) and rate>=10000),
         feedback_steps=steps*n,physics_steps=steps*n*10,feedback_steps_s=rate,substeps_s=rate*10,wall_s=elapsed,
         worlds=n,reset_every=50,reset_isolated=isolated,active_feet=enabled,nonzero_cells=int(np.count_nonzero(s)),
         contact_law='numerical spring, signed reaction, local plastic shift, four-neighbor transport',
         calibrated=False,full_R1=False,ppo_decisions=0,warp_version=wp.__version__)

def gate():
    rows=[read(DATA/(k+'.json')) for k in ['L6_cpu','L6_single','L6_multi','L6_replay','L6_feedback']]
    return dict(ok=True,passed=all(x['passed'] for x in rows) and rows[-1]['calibrated'] is True,
        rigid_matched=rows[3]['matched'],calibrated=rows[-1]['calibrated'],feedback_steps_s=rows[-1]['feedback_steps_s'],
        missing=['calibrated coupled ground replay'] if not rows[-1]['calibrated'] else [])

if __name__=='__main__':
    mode=sys.argv[1]
    f={'single':lambda:throughput(8,100,1),'multi':lambda:throughput(16,100,4),'feedback':throughput,
       'replay':replay,'gate':gate}
    x=f[mode]()
    if mode in ('single','multi'):
        x['passed']=bool(x['reset_isolated'] and x['nonzero_cells'])
    print(json.dumps(x,allow_nan=False))
