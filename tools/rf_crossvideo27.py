"""Native G1 and Franka controls beside a trained policy. No interpolation or video-based scoring."""
from __future__ import annotations

from pathlib import Path
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"scripts"), str(ROOT/"tools")]
from tools.rf_pool import sha, read, write, check

PLAN = "1b32babeb34387f8f8682bdb87dc4fdfc6c87763db467eb5c20f478c5d526d7d"
SEED = 2651001
CASES = (("g1",2729101,1,True), ("g1",2729102,27,False),
         ("panda",2729101,8,False), ("panda",2729101,14,True))
LENGTH = {"g1":125, "panda":80}
FPS, FREEZE = 25, 25


def chosen(robot, panels, trained, won):
    """Post-hoc selection. First matching case in the first declared identity and additional panels."""
    for s,r in zip(panels[2:],trained[2:],strict=True):
        check(s["strength"] == r["strength"] and s["result"]["scenario"] == r["result"]["scenario"],
              "case identity")
        for index, amp in enumerate(s["strength"]):
            if (s["result"]["hold"][index] >= 10) != won or (r["result"]["hold"][index] >= 10) == won:
                continue
            if robot == "g1":
                if not 65 < amp <= 125 or (r if won else s)["failed_at"][index] < 27:
                    continue
            elif not (amp > 24 if won else 12 < amp <= 24):
                continue
            return robot,s["result"]["scenario"],index,won
    raise ValueError("no matching scene in identity")


def summary(robot, series, reference, ix, home):
    """Reconstruct the per-control case conditions from stored post-step states and actual pad bits."""
    import numpy as np
    h = LENGTH[robot]
    nq = 36 if robot == "g1" else 16
    q = series["q"].astype(np.float32)
    v = series["v"].astype(np.float32)
    check(q.shape == (h,nq) and v.shape == (h,nq-1) and np.isfinite(q).all() and np.isfinite(v).all(),
          "motion")
    if robot == "g1":
        z = q[:,2]
        up = 1-2*(q[:,4:6]**2).sum(1)
        dist = (q[:,:2]**2).sum(1)
        speed = (v[:,:2]**2).sum(1)
        good = (z > .69)&(up > .94)&(dist < .04)&(speed < .25)
        bad = (z < .55)|(up < .70)|(dist > .36)
        info = dict(min_up=float(up.min()),max_drift_m=float(np.sqrt(dist.max())))
    else:
        z = q[:,11]
        dist = ((q[:,9:11]-np.asarray(home[9:11],dtype=np.float32))**2).sum(1)
        both = series["pads"].all(1)
        good = (z > .10)&(dist < .01)&(np.abs(q[:,7:9].sum(1)-.04) < .009)&both
        bad = (z < -.01)|(dist > .09)
        check(int(both.sum()) == reference["result"]["two_pads"][ix],"pad evidence")
        info = dict(both=int(both.sum()),max_height_m=float(z.max()),
                    first_both=int(both.argmax()) if both.any() else None)
    held = []
    for x in (good & ~np.maximum.accumulate(bad)):
        held.append((held[-1] if held else 0)+1 if x else 0)
    failed = int(bad.argmax()) if bad.any() else -1
    low = float(z[-10:].min())
    check(reference["failed_at"][ix] == failed and held[-1] == reference["result"]["hold"][ix]
          and low == reference["result"]["min_height"][ix], "case judgment")
    return dict(**info, hold=held[-1], first_failure=failed, last10_min_height_m=low, passed=held[-1]>=10), held


def record(root, folder):
    import numpy as np
    from robofidelity import cross22 as lib, transfer27 as sim, platform26
    from tools import rf_transfer27 as study
    check(lib.mj.__version__ == "4.2.0" and str(lib.t.__version__) == "2.8.0+cu128", "native stack")
    lib.t.set_num_threads(1)
    check(sha(root/"plan.json") == PLAN and read(root/"registration.json")["plan"] == PLAN
          and read(root/"lanes-complete.json")["plan"] == PLAN, "study")
    path = root/"upload/members.json"
    if path.exists():
        check(sha(path) == read(root/"upload/verified.json")["members"], "published manifest")
    else:
        path = root/"members.json"
    members = read(path)
    check(hashlib.sha256((json.dumps(members,sort_keys=True)+"\n").encode()).hexdigest() ==
          "a9f02b29218c33dbd1a0a13939bbf6783419f2301cb88fca9a00df9859982135","transfer archive")
    def get(name):
        p = root/f"receipts/{name}.json"
        check(sha(p) == members[f"receipts/{name}.json"]["sha256"], "receipt hash")
        return study.prior_receipt(root,name)
    folder.mkdir(exist_ok=False,parents=True)
    cases, arrays = [], {}
    counter = 0
    for robot in ("g1","panda"):
        control = "ankle" if robot == "g1" else "zero"
        baseline = get("basic-"+robot)[control]
        k = f"train-{robot}-{SEED}-exchange"
        training = get(k)
        fixed = training["points"]["512"]
        check(fixed["sha256"] == members[f"runs/{k}/u512.pt"]["sha256"], "checkpoint membership")
        checkpoint = study.load(lib,root/f"runs/{k}/u512.pt",fixed)
        check((checkpoint["robot"], checkpoint["seed"], checkpoint["update"]) == (robot,SEED,512),
              "checkpoint")
        nq,nv,nu = lib.SIZES[robot]
        actor,_ = lib.network(nq+nv+nu+3,nu,"cpu",SEED)
        actor.load_state_dict(checkpoint["actor"])
        actor.eval()
        sets = training["terminal"]
        tasks = [(i,s,case,won) for i,(name,s,case,won) in enumerate(CASES) if name == robot]
        for i,s,case,won in tasks:
            check(chosen(robot,baseline,sets,won) == CASES[i], "case rule")
            cases.append(dict(robot=robot,panel=s,index=case,seed=SEED,checkpoint=fixed["sha256"],
                              control=control,pair=[]))
        for idx,scenario in enumerate(study.NEW,2):
            include = [(i,case) for i,s,case,_ in tasks if s == scenario]
            for side,target in enumerate((baseline[idx],sets[idx])):
                track = {i:dict(q=[],v=[],force=[],pads=[],ctrl=[]) for i,_ in include}
                starts = {}
                class Watch(lib.Native):
                    def reset(self, mask, q, v):
                        super().reset(mask,q,v)
                        for i,j in include:
                            starts[i] = np.r_[self.d[j].qpos,self.d[j].qvel]
                    def step(self, u, force):
                        super().step(u,force)
                        for i,j in include:
                            d = self.d[j]
                            z = track[i]
                            z["q"].append(d.qpos.copy())
                            z["v"].append(d.qvel.copy())
                            z["ctrl"].append(d.ctrl.copy())
                            z["force"].append(force[j].numpy().copy())
                            if self.robot == "panda":
                                cube = self.m.geom("box").id
                                touch = {int(b if a == cube else a) for a,b in d.contact.geom if a==cube or b==cube}
                                z["pads"].append([self.m.geom(x+"_finger_pad").id in touch for x in ("left","right")])
                law = platform26.residual(ff=(robot != "g1" or side == 1))
                with patch.object(lib,"Native",Watch):
                    replay = sim.evaluate_panel(lib,robot,actor if side else None,scenario,law)
                check(replay == target, "native panel changed")
                counter += 48
                home = lib.model(robot,1).key(lib.keyframe(robot)).qpos.copy()
                for i,j in include:
                    data = {k:np.stack(v) for k,v in track[i].items() if v}
                    row, held = summary(robot,data,target,j,home)
                    data.update(start=starts[i],held=np.asarray(held,dtype=np.int32))
                    stamp = f"c{i}_{side}_"
                    arrays.update({stamp+k:v for k,v in data.items()})
                    cases[i]["strength"] = target["strength"][j]
                    cases[i]["pair"].append(dict(**row,panel_success=target["result"]["success"]))
                print(robot,scenario,side,"matched",counter,flush=True)
    for i,group in enumerate(cases):
        check(group["pair"][0]["passed"] == CASES[i][3] != group["pair"][1]["passed"], "direction")
        for key in ("start","force"):
            check(np.array_equal(arrays[f"c{i}_0_"+key],arrays[f"c{i}_1_"+key]), "matched inputs")
        f = arrays[f"c{i}_0_force"]
        if group["robot"] == "g1":
            check(np.flatnonzero(np.linalg.norm(f,axis=1)).tolist() == list(range(22,27)),"push window")
    np.savez_compressed(folder/"poses.npz",**arrays)
    write(folder/"cases.json",dict(pairs=cases, verified_cases=counter, plan=PLAN, poses=sha(folder/"poses.npz"),
          native_ms=1, action_ms=20, fps=FPS, freeze_frames=FREEZE, simulation=True,
          scope="Post-hoc transitions. Exact native panels. Display geometry only. No delivery credit."))


def scene(show, lib, robot, cam, opt, case, arrays, cases=CASES):
    """Only the display copy gets colors, visible joint connectors, and a force arrow."""
    import numpy as np
    show.vis.global_.offheight, show.vis.global_.offwidth = 462,736
    show.vis.quality.offsamples = 2
    show.vis.quality.shadowsize = 1024
    show.vis.headlight.ambient[:] = [.42,.44,.46]
    show.vis.headlight.diffuse[:] = [.60,.60,.60]
    show.vis.headlight.specular[:] = [.15,.15,.15]
    opt.geomgroup[:] = 1
    opt.sitegroup[:] = 0
    for i in range(show.ngeom):
        g = show.geom(i)
        if g.name == "floor":
            continue
        body = show.body(int(show.geom_bodyid[i])).name
        if body == "mocap_target":
            g.rgba[3] = 0
            continue
        color = (.81,.86,.90,1.)
        if robot == "g1":
            if any(s in g.name for s in ("foot","pelvis","head")):
                color = (.18,.72,.78,1.)
            if "linkage" in g.name:
                color = (.26,.40,.50,1.)
        elif g.name == "box":
            color = (1.,.54,.08,1.)
        elif g.name.endswith("pad"):
            color = (.07,.77,.70,1.)
        elif "finger" in body:
            color = (.38,.60,.73,1.)
        g.rgba[:] = color
    if robot == "g1":
        failed = int(cases[case][3])
        end = arrays[f"c{case}_{failed}_q"][-1,:2] if case else arrays["c0_0_force"][22]
        axis = end/np.linalg.norm(end)
        center = .52 if case else .27
        cam.lookat[:] = [axis[0]*center,axis[1]*center,.61]
        cam.azimuth = math.degrees(math.atan2(float(axis[1]),float(axis[0])))+90
        cam.elevation,cam.distance = -14,2.19
    else:
        cam.lookat[:] = [.52,.062,.14]
        cam.azimuth,cam.elevation,cam.distance = 82,-16,.463


def overlays(mj, sc, m, d, robot, force):
    import numpy as np
    ink = (.18,.29,.37,1.)
    def line(a,b,width,color=ink,arrow=False):
        a,b = np.asarray(a,dtype=float),np.asarray(b,dtype=float)
        if np.linalg.norm(b-a) < 1e-6:
            return
        check(sc.ngeom < sc.maxgeom, "visual capacity")
        g = sc.geoms[sc.ngeom]
        kind = mj.mjtGeom.mjGEOM_ARROW if arrow else mj.mjtGeom.mjGEOM_CAPSULE
        mj.mjv_initGeom(g,kind,np.zeros(3),np.zeros(3),np.eye(3).ravel(),np.asarray(color,dtype=np.float32))
        mj.mjv_connector(g,kind,width,a,b)
        sc.ngeom += 1
    if robot == "g1":
        for i in range(2,m.nbody):
            top = int(m.body_parentid[i])
            if top:
                line(d.xpos[top],d.xpos[i],.022)
        body = d.body("torso_link")
        lift = body.xmat.reshape(3,3)[:,2]
        line(body.xpos,body.xpos+lift*.43,.035)
        if np.linalg.norm(force) > 0:
            pt = d.xpos[1]
            line(pt-np.r_[force,0.]*.005,pt,.026,(1.,.52,.07,1.),True)
    else:
        for i in range(2,10):
            line(d.xpos[int(m.body_parentid[i])],d.xpos[i],.035)


def render(folder, out, preview=False, *, study=None):
    import mujoco as mj
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from robofidelity import cross22 as lib
    meta = read(folder/"cases.json")
    check(os.getenv("MUJOCO_GL") == "osmesa" and mj.__version__ == "4.2.0","CPU viewer")
    cases=CASES if study is None else study["cases"]
    source=PLAN if study is None else study["plan"]
    verified=384 if study is None else study["verified"]
    check(meta["poses"] == sha(folder/"poses.npz") and meta["plan"] == source and
          len(cases)==len(meta["pairs"])==4 and meta["verified_cases"] == verified and
          meta["fps"] == FPS and meta["freeze_frames"] == FREEZE,
          "published motion")
    out.mkdir(exist_ok=False,parents=True)
    with np.load(folder/"poses.npz",allow_pickle=False) as source:
        raw = {k:source[k] for k in source.files}
    dest = out/("cross-control27.mp4" if study is None else "cross-policy02.mp4")
    fonts = Path("/usr/share/fonts/truetype/dejavu")
    def style(name,size):
        return ImageFont.truetype(str(fonts/f"DejaVuSans{name}.ttf"),size)
    head,body,num,sub,mono = (style("-Bold",32),style("-Bold",21),style("-Bold",32),
                              style("",17),style("Mono",18))
    light,soft,amber = "#f4f6fb","#a2b6ca","#ffc161"
    left,right = "#85bcff","#56dfc3"
    video = None
    if not preview:
        cmd=["ffmpeg","-nostdin","-loglevel","error","-f","rawvideo","-pix_fmt","rgb24","-s","1536x936",
             "-r",str(FPS),"-i","pipe:0","-an","-c:v","libx264","-threads","2" if study is None else "1","-crf","17","-pix_fmt","yuv420p",
             "-movflags","+faststart",str(dest)]
        video = subprocess.Popen(cmd,stdin=subprocess.PIPE)
    try:
        for case,g in enumerate(meta["pairs"]):
            robot = g["robot"]
            g1 = robot == "g1"
            ticks = LENGTH[robot]
            check((robot,g["panel"],g["index"],g["pair"][0]["passed"]) == cases[case],"example")
            check(g["seed"]==(SEED if study is None else study["seeds"][case]),"example seed")
            show = lib.model(robot,1)
            d = mj.MjData(show)
            cam,opt = mj.MjvCamera(),mj.MjvOption()
            scene(show,lib,robot,cam,opt,case,raw,cases)
            frames = sorted({24 if g1 else 4, ticks//2, ticks-1})
            with mj.Renderer(show,height=462,width=736) as renderer:
                for i in (frames if preview else range(ticks)):
                    page=Image.new("RGB",(1536,936),"#091421")
                    paint=ImageDraw.Draw(page)
                    def text(x,y,s,font=sub,color=light):
                        paint.text((x,y),s,font=font,fill=color)
                    name = "G1    /    BALANCE" if g1 else "FRANKA    /    GRASP"
                    text(26,17,f"ROBOFIDELITY   ·   {name}    /    0{case+1} OF 04",mono,right)
                    caption = (f"After a {g['strength']:.1f} N push" if g1 else
                               f"Grasp with a {g['strength']:.2f} mm axis offset")
                    text(24,43,caption,head)
                    text(1036,17,f"SEED {g['seed']}   ·   NATIVE TEST 1 ms",mono,soft)
                    text(1036,48,f"PANEL {g['panel']}    CASE {g['index']:02d}",mono)
                    for side,col in enumerate((left,right)):
                        x = 22+756*side
                        tag = f"c{case}_{side}_"
                        q,force,held = (raw[tag+k] for k in ("q","force","held"))
                        score = g["pair"][side]
                        failed = 0 <= score["first_failure"] <= i
                        title = ("Ankle feedback" if g1 else "Pickup script") if side==0 else "Exchange PPO  /  512"
                        if study is not None:
                            title=study["titles"][robot][side]
                        paint.rounded_rectangle((x,101,x+735,855),radius=12,fill="#132234")
                        paint.rectangle((x,106,x+6,163),fill=col)
                        text(x+20,117,title,body,col)
                        text(x+305,119,f"Panel  {score['panel_success']} / 48",mono,soft)
                        event = "TEST"
                        if failed:
                            event = "FAILED"
                        elif g1:
                            event = ("PRE-PUSH" if i<22 else "PUSH" if i<27 else "RECOVERY")
                        else:
                            event = "GRIP" if i<16 else "LIFT" if i<46 else "HOLD"
                        if i==ticks-1:
                            event="CASE PASS" if score["passed"] else "CASE FAIL"
                        text(x+580,117,event,body,amber if event in ("FAILED","CASE FAIL","PUSH") else col)
                        d.qpos[:] = q[i]
                        d.qvel[:] = raw[tag+"v"][i]
                        d.ctrl[:] = raw[tag+"ctrl"][i]
                        mj.mj_forward(show,d)
                        renderer.update_scene(d,camera=cam,scene_option=opt)
                        overlays(mj,renderer.scene,show,d,robot,force[i])
                        page.paste(Image.fromarray(renderer.render()),(x,164))
                        paint.rounded_rectangle((x+12,177,x+149,209),radius=6,fill="#0d192a")
                        text(x+22,182,f"{(i+1)*.02:.2f} s",mono,light)
                        if not g1:
                            for finger,what in enumerate(("L","R")):
                                touch = raw[tag+"pads"][i,finger]
                                xx = x+632+finger*46
                                paint.rounded_rectangle((xx,177,xx+36,209),radius=5,fill=col if touch else "#182736")
                                text(xx+12,182,what,mono,"#102030" if touch else soft)
                        values = q[:,2] if g1 else q[:,11]
                        limit = .69 if g1 else .1
                        text(x+18,638,"Pelvis height" if g1 else "Block height",sub,soft)
                        text(x+18,662,f"{1000*values[i]:.0f} mm",num,col)
                        text(x+274,638,"Horizontal drift" if g1 else "Dual pad contact",sub,soft)
                        val=f"{1000*np.linalg.norm(q[i,:2]):.0f} mm" if g1 else ("YES" if raw[tag+"pads"][i].all() else "NO")
                        text(x+273,662,val,num)
                        text(x+536,638,"Streak  ·  need 10",sub,soft)
                        text(x+535,662,f"{held[i]} ticks",num)
                        lo,hi=x+21,x+710
                        def point(t,y):
                            return (lo+round((hi-lo)*t/(ticks-1)),814-round(98*np.clip(y/(.90 if g1 else .18),0,1)))
                        if g1:
                            paint.rectangle((point(22,0)[0],710,point(27,0)[0],815),fill="#493c30")
                        ly=point(0,limit)[1]
                        for step in range(lo,hi,12):
                            paint.line((step,ly,step+6,ly),fill=amber,width=2)
                        text(x+580,ly+3,f"{int(1000*limit)} mm",mono,amber)
                        if i:
                            paint.line([point(j,values[j]) for j in range(i+1)],fill=col,width=4)
                        px,py=point(i,values[i])
                        paint.ellipse((px-5,py-5,px+5,py+5),fill=light)
                        if failed:
                            xx=point(score["first_failure"],0)[0]
                            paint.line((xx,710,xx,815),fill="#f48b71",width=3)
                        text(lo,821,"0 s",sub,soft)
                        text(hi-52,821,"2.5 s" if g1 else "1.6 s",sub,soft)
                    tip = "Push interval in gold    /    First failure in red" if g1 else "L and R show the recorded finger-pad contacts"
                    text(23,875,tip,mono,light)
                    text(23,904,"Height is one condition. Passing requires a final streak of 10 good actions.",sub,soft)
                    text(1084,875,"CPU SIMULATION   ·   "+("END FRAME" if i==ticks-1 else "0.5x SPEED"),mono,soft)
                    text(1084,904,"Selected cases   /   display geometry",sub,soft)
                    if i in frames and (preview or study is None):
                        page.save(out/f"case-{case}-{i}.png")
                    if video is not None:
                        pixels=page.tobytes()
                        video.stdin.write(pixels)
                        if i==ticks-1:
                            for _ in range(FREEZE):
                                video.stdin.write(pixels)
            print(case,"done",flush=True)
    finally:
        if video is not None:
            video.stdin.close()
            check(video.wait() == 0,"video encoder")
    if preview:
        return
    streams=json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-show_entries",
            "stream=codec_type,nb_read_frames,width,height,duration,r_frame_rate","-of","json",str(dest)]))
    stream, = streams["streams"]
    check(stream["codec_type"]=="video" and (stream["width"],stream["height"])==(1536,936) and
          stream["r_frame_rate"]=="25/1" and int(stream["nb_read_frames"])==510 and
          float(stream["duration"])==20.4,"stream")
    write(out/"video.json",dict(**meta,stream=stream,name=dest.name,bytes=dest.stat().st_size,sha256=sha(dest)))


if __name__ == "__main__":
    check(os.getenv("CUDA_VISIBLE_DEVICES")=="-1", "CPU only")
    os.environ.update(MUJOCO_GL="osmesa",PYOPENGL_PLATFORM="osmesa")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("op",choices=("record","preview","render"))
    p.add_argument("source",type=Path)
    p.add_argument("dest",type=Path)
    args=p.parse_args()
    if args.op=="record":
        record(args.source,args.dest)
    else:
        render(args.source,args.dest,args.op=="preview")
