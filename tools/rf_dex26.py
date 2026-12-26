"""Learning, independent evaluation and checkpoint clocks for the first LEAP Hand cohorts."""
from __future__ import annotations
from pathlib import Path
import json
import math
import time
from tools.rf_pool import check,read,sha,write

TASKS=("spin","reorient","hold")
POINTS=(128,256,384,448,512)
PANEL=2687801
SEEDS=tuple(range(2681001,2681009))
UPDATES=512
WORLDS=32


def jobs(root):
    d={}
    for task in TASKS:
        d["zero-"+task]=dict(kind="passive",cpu=True,task=task,seed=PANEL,worlds=WORLDS)
    for start in (0,4):
        for task in TASKS:
            for seed in SEEDS[start:start+4]:
                for dt in ((2,5) if seed%2 else (5,2)):
                    key=f"{task}-{seed}-{dt}"
                    d[key]=dict(kind="learn",cpu=True,task=task,seed=seed,dt=dt,updates=UPDATES,
                                worlds=WORLDS,points=list(POINTS),panel=PANEL,needs=["zero-"+task])
    return d


def evaluate(task,policy,seed=PANEL,n=WORLDS,dt=1.,command="flex",keep=False):
    import torch as t
    from robofidelity import dex26 as h
    tic=time.perf_counter()
    p=h.Native(n,dt,audit=True)
    scene=h.Scene(p,task,seed,False)
    B=lambda:t.zeros(n,dtype=t.bool)
    L=lambda:t.zeros(n,dtype=t.long)
    A=lambda:t.zeros(n)
    lost,limited=B(),B()
    first=L()+h.HORIZON
    changes,turns,met,two,held=L(),L(),L(),L(),L()
    last=L()
    spin,off,net,largest,speed,angle_sum,best=A(),A(),A(),A(),A(),A(),A()+math.pi
    goal_history=L()
    table=[]
    with t.no_grad():
        for tick in range(h.HORIZON):
            if policy is not None:
                action=policy(scene.observe()).tanh()
            else:
                action=t.zeros(n,16)
                if command=="home":
                    action.fill_(-.15/h.SCALE)
                elif command=="open":
                    action.copy_((-scene.neutral/h.SCALE).clamp(-1.,1.))
            fields,angle,outside=scene.advance(action)
            r,fall,_,goal,yaw,cross,_,near,exceeded=fields
            first=t.where(fall&~lost,tick+1,first)
            limited|=exceeded&~lost
            lost|=fall
            largest=t.maximum(largest,outside*(~lost))
            live=~lost
            active=live&p.support
            grip=active&(near>=math.exp(-700*.08**2))&(p.q[:,18]>-.03)
            held=t.where(grip,held+1,0)
            if tick>=h.SETTLE:
                spin+=yaw*active
                off+=cross*active
                net+=yaw*live
                two+=((p.touch&(p.touch-1))!=0)&live
                changes+=((p.touch!=last)&active).long()
                turns+=((yaw>0)&active).long()
                speed+=live.float()
                best=t.minimum(best,t.where(live,angle,math.pi))
                # For continuous manipulation all three successful samples must have support.
                goal_history=t.where(active&(angle<=h.GOAL),goal_history+1,0)
                met+=(goal&(goal_history>=3)).long()
                goal_history=t.where(goal,0,goal_history)
                angle_sum+=angle*live
            last=p.touch.clone()
            if keep:
                table.append(t.cat((p.q.clone(),p.v.clone(),action,scene.goal_id[:,None],p.touch[:,None],
                                   p.support[:,None],lost[:,None],angle[:,None],yaw[:,None]),1))
    retained=(~lost)&(held>=10)
    good=retained&~limited
    if task=="spin":
        good&=(spin>=math.pi)&(changes>=2)
    if task=="reorient":
        good&=(met>=1)
    check(not p.warnings,"MuJoCo warning")
    z=dict(scenario=seed,n=n,task=task,judge_ms=dt,control_ms=50,commands=h.HORIZON,
        success=int(good.sum()),held=int(retained.sum()),drop=int(lost.sum()),limit=int(limited.sum()),
        max_limit_rad=float(largest.max()),double_goal=int(((met>=2)&retained&~limited).sum()),
        support_yaw_mean=float(spin.mean()),axis_error_sum_mean=float(off.mean()),goals=int(met.sum()),
        per_case=dict(first=first.tolist(),qualified=good.tolist(),drop=lost.tolist(),limited=limited.tolist(),
            hold=held.tolist(),support_yaw=spin.tolist(),all_yaw=net.tolist(),off_axis=off.tolist(),
            tip_changes=changes.tolist(),two_tip=two.tolist(),goals=met.tolist(),
            best_angle=best.tolist(),avg_angle=(angle_sum/speed.clamp_min(1)).tolist(),live=speed.tolist()),
        seconds=time.perf_counter()-tic)
    return z,t.stack(table) if keep else None


def passive(job):
    from robofidelity import dex26 as h
    h.t.set_num_threads(1)
    rows={}
    for base in ("flex","home"):
        rows[base]=evaluate(job["task"],None,job["seed"],job["worlds"],command=base)[0]
        print(base,rows[base]["success"],rows[base]["drop"],flush=True)
    return dict(eligible=True,controls=rows,scope="Fixed untrained commands, 1 ms judge")


def train(folder,job):
    from robofidelity import dex26 as h
    import numpy as np
    t=h.t
    t.set_num_threads(1)
    task,seed,dt,n=(job[k] for k in ("task","seed","dt","worlds"))
    tic=time.perf_counter()
    learner=h.Agent(t.device("cpu"),seed)
    initial=h.digest(learner.actor.state_dict())
    plant=h.Native(n,dt)
    scene=h.Scene(plant,task,seed,True)
    initial_score=evaluate(task,learner.actor,job["panel"],n)[0]
    clocks=dict(rollout=0.,learner=0.,persistence=0.,judge=initial_score["seconds"])
    saved={}
    log=folder/"progress.jsonl"
    with log.open("x") as f:
        for u in range(1,job["updates"]+1):
            start=time.perf_counter()
            batch=learner.collect(scene)
            b=time.perf_counter()
            outcome=learner.update(batch)
            c=time.perf_counter()
            check(learner.updates==u and not plant.warnings,"clock or warning")
            clocks["rollout"]+=b-start
            clocks["learner"]+=c-b
            print(json.dumps(outcome,allow_nan=False),file=f,flush=True)
            if u%16==0:
                print(task,dt,u,round(outcome["reward"],4),outcome["drops"],outcome["goals"],flush=True)
            if u in job["points"]:
                state=learner.snapshot()
                path=folder/f"u{u}.pt"
                t.save(dict(state,task=task,seed=seed,dt=dt),path)
                loaded=t.load(path,map_location="cpu",weights_only=True)
                check(loaded["updates"]==u and loaded["actor_hash"]==h.digest(loaded["actor"]) and
                      len(loaded["optimizer"]["state"])==len(learner.params) and
                      all(int(x["step"])==u*16 for x in loaded["optimizer"]["state"].values()),"save clock")
                model=h.Agent(t.device("cpu"),seed).actor
                model.load_state_dict(loaded["actor"])
                clocks["persistence"]+=time.perf_counter()-c
                verdict,trace=evaluate(task,model.eval(),job["panel"],n,keep=(u==job["updates"]))
                clocks["judge"]+=verdict["seconds"]
                if trace is not None:
                    np.savez_compressed(folder/"trace.npz",states=trace.numpy())
                saved[u]=dict(checkpoint=sha(path),actor=loaded["actor_hash"],score=verdict,
                              elapsed=time.perf_counter()-tic)
                print("judge",u,verdict["success"],verdict["drop"],verdict["goals"],
                      round(verdict["support_yaw_mean"],4),flush=True)
    check(saved[job["updates"]]["actor"]!=initial,"no learning")
    return dict(eligible=True,initial=initial,initial_score=initial_score,saved=saved,clocks=clocks,
        updates=learner.updates,adam=16*learner.updates,wall_s=time.perf_counter()-tic,
        steps=n*h.ROLLOUT*learner.updates,physics_steps=n*h.ROLLOUT*learner.updates*plant.sub,
        log=sha(log),trace=sha(folder/"trace.npz"),version=plant.mj.__version__,
        scope="Development PPO. Fresh 1 ms native judge, common cases, CPU training only. Completion is not qualification.")


def measure(root,folder,job):
    return passive(job) if job["kind"]=="passive" else train(folder,job)
