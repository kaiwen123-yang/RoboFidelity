"""Matched GPU PPO task variants and native independent validation for all three hand objectives."""
from __future__ import annotations

from tools.rf_pool import check,read,write,sha
from tools import rf_dex26 as study
from pathlib import Path
import json
import time

W=1024
SEEDS=(2693001,2693002)
MODES=(("spin","base"),("spin","motion"),("reorient","base"),("reorient","motion"),("hold","base"))
PANELS=(study.PANEL,2698102)


def jobs(root):
    d={}
    for step in (5,2):
        d[f"physics-{step}"]=dict(kind="physics",ms=step,worlds=W,seed=2699991)
    for b,s in enumerate(SEEDS,1):
        variants=[(task,arm,dt) for task,arm in MODES for dt in (5,2)]
        for task,arm,dt in (variants if b==1 else variants[::-1]):
            key=f"u{b}-{task}-{arm}-{dt}"
            d[key]=dict(kind="ppo",ms=dt,worlds=W,task=task,arm=arm,seed=s,updates=512,
                        points=list(study.POINTS),needs=[f"physics-{dt}"])
            d["native-"+key]=dict(kind="judge",cpu=True,task=task,arm=arm,seed=s,ms=dt,
                                  points=list(study.POINTS),panels=list(PANELS),needs=[key])
    return d


def physics(job):
    """Same commands from the same pose on native and CUDA backend. Also check a device repeat."""
    from robofidelity import dex26 as h
    from robofidelity.hand_gpu26 import Device
    t=h.t
    n=job["worlds"]
    ms=job["ms"]
    dev=Device(n,ms)
    cpu=h.Native(32,ms)
    base=h.Scene(cpu,"spin",job["seed"],False)
    g=t.Generator().manual_seed(job["seed"]+1)
    actions=t.rand(16,32,16,generator=g)*.6-.3
    poses=[]
    inputs=[]
    for j in range(16):
        cmd=base.neutral+h.SCALE*(actions[j] if j>=h.SETTLE else 0.)
        cmd=cmd.expand(32,16).contiguous().clamp(base.lower,base.upper)
        push=base.push*(j==base.start_push)[:,None].float()
        inputs.append((cmd,push))
        cpu.step(cmd,push)
        poses.append(cpu.q.clone())
    refs=t.stack(poses)
    repeat=[]
    clocks=[]
    for trial in range(2):
        init=h.Scene(h.Native(32,ms),"spin",job["seed"],False)
        dev.reset(t.ones(n,dtype=t.bool,device="cuda"),init.p.q.repeat(n//32,1).cuda(),
                  init.p.v.repeat(n//32,1).cuda())
        output=[]
        t.cuda.synchronize()
        tic=time.perf_counter()
        for ctrl,force in inputs:
            dev.step(ctrl.repeat(n//32,1).cuda(),force.repeat(n//32,1).cuda())
            output.append(dev.q.clone())
        t.cuda.synchronize()
        clocks.append(time.perf_counter()-tic)
        repeat.append(t.stack(output).cpu())
    a,b=repeat
    check(bool(t.isfinite(a).all()&t.isfinite(b).all()),"invalid state")
    e=(a[:,:32,16:19]-refs[:,:,16:19]).norm(dim=2)
    angle=h.error(a[:,:32,19:].reshape(-1,4),refs[:,:,19:].reshape(-1,4)).norm(dim=1).view(16,-1)
    def err(x):
        return dict(median=float(x.median()),p95=float(t.quantile(x,.95)),max=float(x.max()))
    same=t.equal(a.view(t.uint8),b.view(t.uint8))
    replicate=t.equal(a,a[:,:32].repeat(1,n//32,1))
    lost=(a[-1,:32,18]<-.05)!=(refs[-1,:,18]<-.05)
    info=dev.diagnostics()
    ok=bool(same and replicate and info["capacity_or_invalid"]==0 and e[-1].median()<.005 and
            angle[-1].median()<.20 and int(lost.sum())<=2)
    return dict(eligible=ok,repeat=same,replicate=replicate,pose_error=err(e[-1]),
                angle_error=err(angle[-1]),episodes_with_z_disagreement=int(lost.sum()),counts=info,
                clocks=clocks,scope="16 actions. 32 paired initial states duplicated at 1024 worlds. Development validation only.")


def train(folder,job):
    from robofidelity import dex26 as h
    from robofidelity.hand_gpu26 import Device,ActiveScene
    t=h.t
    seed,n,task=job["seed"],job["worlds"],job["task"]
    tic=time.perf_counter()
    plant=Device(n,job["ms"])
    obj=h.Scene if job["arm"]=="base" else ActiveScene
    env=obj(plant,task,seed,True)
    net=h.Agent(plant.device,seed)
    init=h.digest(net.actor.state_dict())
    t.cuda.synchronize()
    start=time.perf_counter()
    elapsed=[0.,0.,0.]
    times={}
    log=folder/"progress.jsonl"
    saved={}
    with log.open("x") as f:
        for u in range(1,job["updates"]+1):
            t.cuda.synchronize()
            a=time.perf_counter()
            batch=net.collect(env)
            t.cuda.synchronize()
            b=time.perf_counter()
            row=net.update(batch)
            t.cuda.synchronize()
            c=time.perf_counter()
            check(net.updates==u,"private clock")
            print(json.dumps(row,allow_nan=False),file=f,flush=True)
            if u in job["points"]:
                snap=net.snapshot()
                path=folder/f"u{u}.pt"
                t.save(dict(snap,task=task,seed=seed,arm=job["arm"],ms=job["ms"]),path)
                loaded=t.load(path,map_location="cpu",weights_only=True)
                check(loaded["actor_hash"]==h.digest(loaded["actor"]) and
                      all(int(v["step"])==u*16 for v in loaded["optimizer"]["state"].values()),"checkpoint")
                saved[u]=dict(sha256=sha(path),actor=loaded["actor_hash"],warnings=plant.diagnostics())
                times[u]=time.perf_counter()-tic
            if u%16==0:
                print(task,job["arm"],u,round(row["reward"],5),row["goals"],row["drops"],flush=True)
            elapsed[0]+=b-a
            elapsed[1]+=c-b
            elapsed[2]+=time.perf_counter()-c
    warnings=plant.diagnostics()
    check(init!=saved[512]["actor"],"unchanged policy")
    return dict(eligible=warnings["capacity_or_invalid"]==0,warning_counts=warnings,
                phases=dict(simulation_rollout=elapsed[0],optimization=elapsed[1],records=elapsed[2]),
                init_s=start-tic,inside_s=time.perf_counter()-tic,clocks=times,
                worlds=n,decisions=n*32*512,physics_steps=plant.sub*n*32*512,log=sha(log),
                initial=init,saved=saved,peak_torch_bytes=t.cuda.max_memory_allocated(),
                scope="Batched worlds for one policy. Native evaluation is a separate dependent task.")


def judge(root,folder,job):
    from robofidelity import dex26 as h
    t=h.t
    t.set_num_threads(1)
    key=job["needs"][0]
    r=read(root/"receipts"/(key+".json"))
    check(all(r["job"][k]==job[k] for k in ("task","arm","seed","ms")),"identity")
    agent=h.Agent(t.device("cpu"),job["seed"])
    check(h.digest(agent.actor.state_dict())==r["initial"],"initial policy")
    scores={}
    for step in (0,*job["points"]):
        if step:
            path=root/"runs"/key/f"u{step}.pt"
            cp=r["saved"][str(step)]
            check(sha(path)==cp["sha256"],"input")
            ck=t.load(path,map_location="cpu",weights_only=True)
            check(ck["updates"]==step and h.digest(ck["actor"])==cp["actor"],"weights")
            agent.actor.load_state_dict(ck["actor"])
        scores[step]=[]
        for j,panel in enumerate(job["panels"]):
            case,trace=study.evaluate(job["task"],agent.actor.eval(),panel,32,dt=1.,keep=(step==512))
            scores[step].append(case)
            if trace is not None:
                h.np.savez_compressed(folder/f"panel-{j}.npz",states=trace.numpy())
        print(key,step,[(x["success"],x["drop"],x["goals"]) for x in scores[step]],flush=True)
    return dict(eligible=True,scores=scores,control_hash=sha(ROOT/"tools/rf_dex26.py"),
                scope="Original 1 ms CPU judge and two 32-case panels. Finished does not mean qualified.")


ROOT=Path(__file__).resolve().parents[1]


def measure(root,folder,job):
    if job["kind"]=="physics":
        return physics(job)
    if job["kind"]=="ppo":
        return train(folder,job)
    return judge(root,folder,job)
