"""Native paired replays for the January G1 and Franka study. Never change the evaluation controller."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools import rf_crossvideo27 as video,rf_cross02 as cross,rf_blocks02 as frames
from tools.rf_pool import check,sha,read,write
from tools.rf_drift29 import receipt
from tools.rf_reconcile26 import signature

PLAN="6257538d7618fe5fb2f3a59ab9d21b397fd8899e3451d6fb1c766a5ad82478f5"
MEMBERS="85de93a48d1721e4df67134b2519a7d3fc1f8b3599ce7ab4b5c1eb58e7a89e00"
PANEL=2739601
CASES=(("g1",PANEL,24,True),("g1",PANEL,16,False),("panda",PANEL,10,True),("panda",PANEL,10,False))
SEEDS=(2739101,2739101,2739102,2739113)
METHODS={"g1":("zero","fixed1"),"panda":("random","signed")}
DISPLAY=dict(cases=CASES,seeds=SEEDS,verified=288,plan=PLAN,
             titles={"g1":("Zero residual","1 ms PPO  /  512"),"panda":("Random  /  512","Signed  /  512")})


def jobs(root):
    base=root.parent/"cross02"
    check(sha(base/"plan.json")==PLAN==read(base/"lanes-complete.json")["plan"] and
          sha(base/"upload/members.json")==MEMBERS==read(base/"upload/verified.json")["members"],
          "signed native release")
    for name in ("robofidelity/cross22.py","robofidelity/transfer27.py","robofidelity/platform26.py",
                 "tools/rf_trigger27.py","tools/rf_cross02.py"):
        check(sha(ROOT/name)==sha(base/"repo"/name),"native task changed")
    return dict(report=dict(kind="record",cpu=True,python="py42",parent=PLAN,panels=list(cross.SCENES),
                 hold=["../cross02/lanes-complete.json#plan","==",PLAN]),
                render=dict(kind="render",cpu=True,python="py42",needs=["report"]))


def status(height,contact,held,bad):
    """A necessary-condition audit, excluding the ambiguous remainder from causal labels."""
    high=height>.10
    pads=contact>=10
    ok=held>=10
    check(not ok or (high and pads and bad<0),"necessary conditions")
    if ok:
        return "passed"
    if not high and not pads:
        return "low_short"
    if not high:
        return "low"
    if not pads:
        return "short"
    return "other"


def full_audit(load):
    from collections import Counter
    by_seed={}
    for s in cross.SEEDS:
        a,b=[load(f"train-panda-{s}-{arm}")["terminal"] for arm in METHODS["panda"]]
        masks=[frames.raw("panda",q) for q in (a,b)]
        check(masks[0][1]==masks[1][1],"actual panels")
        table=Counter()
        for x,y in zip(a,b,strict=True):
            check(x["strength"]==y["strength"],"same box")
            def flags(z):
                r=z["result"]
                return [status(*row) for row in zip(r["min_height"],r["two_pads"],r["hold"],z["failed_at"],strict=True)]
            for i,j in zip(flags(x),flags(y),strict=True):
                table[i+"-"+j]+=1
        check(sum(table.values())==192,"case table")
        by_seed[str(s)]=dict(table)
    overall=sum((Counter(z) for z in by_seed.values()),Counter())
    return dict(each=by_seed,total=dict(overall),order=list(METHODS["panda"]))


def secondary(robot,data):
    import numpy as np
    def first(mask):
        return int(np.argmax(mask)) if np.any(mask) else None
    if robot=="g1":
        q=data["q"]
        drift=np.linalg.norm(q[:,:2],axis=1)
        up=1-2*np.square(q[:,4:6]).sum(1)
        return dict(drift20cm=first(drift>=.2),low55cm=first(q[:,2]<.55),up70=first(up<.70),
                    drift60cm=first(drift>.6),drift_end_m=float(drift[-1]))
    b=data["pads"].all(1)
    grip=0
    longest=0
    for v in b:
        grip=grip+1 if v else 0
        longest=max(grip,longest)
    return dict(height10cm=first(data["q"][:,11]>.10),longest_pad_streak=longest,
                last10_pad_ticks=int(b[-10:].sum()))


def record(root,folder):
    import numpy as np
    from robofidelity import cross22 as lib,platform26,transfer27 as sim
    check(lib.mj.__version__=="4.2.0","original simulator")
    lib.t.set_num_threads(1)
    parent=root.parent/"cross02"
    check(sha(parent/"upload/members.json")==MEMBERS and
          sha(parent/"plan.json")==PLAN==read(parent/"lanes-complete.json")["plan"],"published records")
    members=read(parent/"upload/members.json")
    def load(name):
        check(sha(parent/f"receipts/{name}.json")==members[f"receipts/{name}.json"]["sha256"],"receipt")
        return receipt(parent,name)
    audit=full_audit(load)
    arrays={}
    cases=[dict(robot=r,seed=s,panel=h,index=i,pair=[]) for (r,h,i,_),s in zip(CASES,SEEDS,strict=True)]
    trials=0
    for robot,s,keys in (("g1",SEEDS[0],(0,1)),("panda",SEEDS[2],(2,)),("panda",SEEDS[3],(3,))):
        for side,method in enumerate(METHODS[robot]):
            if method=="zero":
                z=load("control-"+robot)["results"]["zero"]
                actor=None
                identity=None
            else:
                name=f"train-{robot}-{s}-{method}"
                row=load(name)
                z=row["terminal"]
                point=row["points"]["512"]
                path=f"runs/{name}/u512.pt"
                check(point["sha256"]==members[path]["sha256"],"model membership")
                ck=cross.old.prior.load(lib,parent/path,point)
                actor=cross.old.actor(lib,robot,s,ck)
                identity=point["sha256"]
            target=z[cross.SCENES.index(PANEL)]
            check(target["result"]["scenario"]==PANEL,"correct panel")
            track={n:dict(q=[],v=[],ctrl=[],force=[],pads=[]) for n in keys}
            start={}
            class Watch(lib.Native):
                def reset(self,mask,q,v):
                    super().reset(mask,q,v)
                    for n in keys:
                        data=self.d[CASES[n][2]]
                        start[n]=np.r_[data.qpos,data.qvel]
                def step(self,u,force):
                    super().step(u,force)
                    for n in keys:
                        index=CASES[n][2]
                        d=self.d[index]
                        for k,value in (("q",d.qpos),("v",d.qvel),("ctrl",d.ctrl),("force",force[index].numpy())):
                            track[n][k].append(value.copy())
                        if robot=="panda":
                            box=self.m.geom("box").id
                            touch={int(b if a==box else a)for a,b in d.contact.geom if a==box or b==box}
                            track[n]["pads"].append([self.m.geom(x+"_finger_pad").id in touch for x in ("left","right")])
            law=platform26.residual()
            with patch.object(lib,"Native",Watch):
                replay=sim.evaluate_panel(lib,robot,actor,PANEL,law)
            check(replay==target,"replay of all 48 cases")
            trials+=48
            home=lib.model(robot,1).key(lib.keyframe(robot)).qpos.copy()
            for n in keys:
                ix=CASES[n][2]
                data={k:np.stack(t) for k,t in track[n].items() if t}
                result,held=video.summary(robot,data,target,ix,home)
                check(result["passed"]==(CASES[n][3] if side==0 else not CASES[n][3]),"example reversal")
                data.update(held=np.asarray(held,dtype=np.int32),start=start[n])
                arrays.update({f"c{n}_{side}_"+k:v for k,v in data.items()})
                strength=target["strength"][ix]
                check(cases[n].setdefault("strength",strength)==strength,"common disturbances")
                cases[n]["pair"].append(dict(**result,**secondary(robot,data),method=method,checkpoint=identity,
                    panel_success=target["result"]["success"],panel_digest=signature(replay)))
            print(robot,s,method,trials,flush=True)
    for n in range(len(CASES)):
        for k in ("start","force"):
            check(np.array_equal(arrays[f"c{n}_0_{k}"],arrays[f"c{n}_1_{k}"]),"initial or applied differences")
        if n<2:
            check(np.flatnonzero(np.linalg.norm(arrays[f"c{n}_0_force"],axis=1)).tolist()==list(range(22,27)),
                  "push interval")
    check(trials==DISPLAY["verified"] and np.array_equal(arrays["c2_0_start"],arrays["c3_0_start"]),
          "same box with opposite effects")
    np.savez_compressed(folder/"poses.npz",**arrays)
    motion=dict(pairs=cases,verified_cases=trials,plan=PLAN,poses=sha(folder/"poses.npz"),
                native_ms=1,action_ms=20,fps=video.FPS,freeze_frames=video.FREEZE,simulation=True,
                scope="Selected after inspecting these development results. All control and model inputs are signed.")
    write(folder/"cases.json",motion)
    write(folder/"comparison.json",dict(motion=motion,grasp=audit,formal_speedup=None))
    return dict(eligible=True,inputs=sha(folder/"cases.json"),poses=motion["poses"],
                evidence=sha(folder/"comparison.json"),verified_cases=trials)


def measure(root,folder,j):
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="-1","CPU only")
    if os.nice(0)<18:
        os.nice(18-os.nice(0))
    if j["kind"]=="record":
        return record(root,folder)
    check(j["kind"]=="render","renderer")
    source=root/"runs/report"
    prior=receipt(root,"report")
    check(sha(source/"cases.json")==prior["inputs"] and sha(source/"poses.npz")==prior["poses"],"render inputs")
    out=folder/"output"
    env=dict(os.environ,MUJOCO_GL="osmesa",PYOPENGL_PLATFORM="osmesa",LP_NUM_THREADS="1",
             LD_PRELOAD="/usr/lib/x86_64-linux-gnu/libstdc++.so.6")
    subprocess.run([sys.executable,"-B","-u",str(Path(__file__).resolve()),str(source),str(out)],
                   env=env,check=True)
    z=read(out/"video.json")
    check(z["name"]=="cross-policy02.mp4" and z["sha256"]==sha(out/z["name"]) and
          int(z["stream"]["nb_read_frames"])==510,"final frames")
    return dict(eligible=True,sha256=z["sha256"],bytes=z["bytes"],frames=510,duration_s=20.4,
                name=z["name"],stream=z["stream"],poses=z["poses"])


if __name__=="__main__":
    check(os.environ["CUDA_VISIBLE_DEVICES"]=="-1" and os.environ["MUJOCO_GL"]=="osmesa","CPU only")
    video.render(Path(sys.argv[1]),Path(sys.argv[2]),study=DISPLAY)
