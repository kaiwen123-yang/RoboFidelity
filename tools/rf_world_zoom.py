"""Post-hoc refinement of the single terminal discrepancy in the 8015 stress check."""
import inspect
import os
from pathlib import Path
import sys
import hashlib
import torch as t
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools import rf_world_limit as diag
from tools import rf_world_state as st


def capture(root,panel):
    # Use exactly the recorded 16-wide inference path. Do not reselect by the finer answers.
    text=inspect.getsource(diag.run)
    stop="    samples=["
    st.check(text.count(stop)==1,"boundary collector changed")
    scope=dict(vars(diag))
    exec(compile(text.split(stop)[0]+"    return saved,robot,plan,actor,critic\n","<parent-trace>","exec"),scope)
    return scope["run"](root,"fixed",panel)


@t.no_grad()
def analyze(root):
    r=st.load(root/"boundary/fixed-0.json")
    different=[v for v in r["rows"] if len({x["term"] for x in v["arms"].values()})>1]
    st.check(len(different)==1 and r["source"]==st.digest(diag.__file__),"diagnostic source")
    event=different[0]
    saved,robot,plan,actor,critic=capture(root,0)
    w=event["world"]
    tick,parent,_,prev,gyro,action,nx,phase,omega=next(v for v in saved[w] if v[0]==event["tick"])
    st.check(hashlib.sha256(parent).hexdigest()==event["parent"],"different parent")
    m=robot.models["H"]
    rows=[]
    for tol in (1.e-8,1.e-12):
        for sub in (5,10,20,40,80,160,320,640,1280,2560):
            m.opt.timestep=.002/sub
            m.opt.tolerance=tol
            d=st.mj.MjData(m)
            st.mj.mj_setState(m,d,parent,robot.spec)
            clock=d.time
            st.mj.mj_step(m,d,nstep=10*sub)
            st.check(abs(d.time-clock-.02)<1.e-9,"clock")
            q=t.tensor(d.qpos,dtype=t.float32)[None]
            v=t.tensor(d.qvel,dtype=t.float32)[None]
            flag,up=diag.terminal(q,robot)
            obs=st.fx.observation(q[:,7:]-robot.q0[7:],v[:,6:],.5*(v[:,3:6]+prev),
                       gyro+.02*(v[:,5]-omega),action[None],nx[None],phase[None],"track")
            boot=float(critic(obs).item())
            now=int(flag[0])
            if tol==1.e-8 and sub<=40:
                original=event["arms"][{5:"L",10:"H",20:"F",40:"Q"}[sub]]
                st.check(original["term"]==now and original["up"]==float(up[0]),"original terminal")
            later=None
            if not now:
                new_action=actor(obs).tanh()[0]
                ctrl=robot.q0[7:]+robot.scale*new_action
                ctrl[::3]+=plan[w,6]
                d.ctrl[:]=ctrl.clamp(robot.lo,robot.hi).numpy()
                st.mj.mj_step(m,d,nstep=10*sub)
                later=int(diag.terminal(t.tensor(d.qpos,dtype=t.float32)[None],robot)[0].item())
            st.check(not sum(a.number for a in d.warning),"solver warning")
            rows.append(dict(step_ms=2/sub,tolerance=tol,up=float(up[0]),flag=now,boot=boot,
                             terminal_and_boot=-5. if now else .99*boot,following_flag=later))
    return dict(schema="rf.world.threshold.v1",source=st.digest(__file__),actor=r["checkpoint"],
                world=w,tick=tick,parent=event["parent"],rows=rows)


if __name__=="__main__":
    root=Path(os.environ["P2"])
    st.save(root/"boundary/zoom.json",analyze(root))
