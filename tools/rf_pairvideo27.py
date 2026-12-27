"""Compare signed native hand evaluations using the actual checkpoint poses. No training."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"scripts"), str(ROOT/"tools")]
from tools.rf_pool import check, sha, read, write

PLAN = "e5158921af9ac99d19de7ecb422dd802c3545321c72513616293834af4cb84be"
CASES = ((2, 2693225, 1, 15, 448, "Both score 57 / 64. Only one clears the drop limit."),
         (1, 2693205, 0, 8, 384, "More training, less rotation."),
         (2, 2693222, 1, 7, 384, "A full turn still needs a secure finish."))


def load_series(values, expected):
    import numpy as np
    check(values.shape == (100, 67) and np.isfinite(values).all(), "broken state series")
    live = values[:, 64] == 0
    supported = (values[:, 63] != 0) & live
    active = supported & (np.arange(100) >= 6)
    yaw = np.cumsum(values[:, 66]*active)
    tips = values[:, 62].astype(int)
    changed = np.cumsum(active & (tips != np.r_[0,tips[:-1]]))
    held = []
    for here in (supported & (np.linalg.norm(values[:, 16:19]-[.11,0.,.03],axis=1) <= .08)
                 & (values[:,18] > -.03)):
        held.append((held[-1] if held else 0)+1 if here else 0)
    q = expected
    check(abs(float(yaw[-1])-q["support_yaw"]) <= 3.e-5 and int(changed[-1]) == q["tip_changes"]
          and held[-1] == q["hold"] and bool((~live).any()) == q["drop"], "verdict drift")
    end = int(np.flatnonzero(~live)[0]) if not live.all() else 99
    check(end+1 == q["first"] if q["drop"] else q["first"] == 100, "clock drift")
    return yaw*(180./math.pi), tips, changed, held, live, end


SECOND = "df63a0edb4aa07d6b4aef7e512be25108997efefa3a06ad1d0d9254a3d0d2b82"
PAIRED_TITLES = ("Same training seed, same test case, two step sizes.",
                 "How far can each policy turn the cube?",
                 "Turn angle and final grip are separate checks.")


def inputs_at(root, other, step):
    if other is None:
        return [(root, PLAN, "pool6", 5, step), (root, PLAN, "pool6", 5, 512)]
    return [(root, PLAN, "pool6", 5, 512), (other, SECOND, "pool6g", 2, 512)]


def record(root, out, other=None):
    import numpy as np
    from tools import rf_handshare26 as base
    from tools.rf_dex26 import evaluate
    from robofidelity import dex26 as h
    t = h.t
    t.set_num_threads(1)
    for target,plan in [(root,PLAN)]+([(other,SECOND)] if other is not None else []):
        check(sha(target/"plan.json")==read(target/"lanes-complete.json")["plan"]==plan, "source")
    out.mkdir(parents=True, exist_ok=False)
    cases = []
    states = []
    for block,seed,panel,idx,u,title in CASES:
        key = f"train-{block}-shared"
        s = str(seed)
        group = []
        identity = None
        if other is not None:
            title = PAIRED_TITLES[len(cases)]
        for target,plan,mode,ms,update in inputs_at(root,other,u):
            history = read(target/f"receipts/{key}.json")
            check(history["id"]==key and history["eligible"] and history["plan"]==plan and
                  history["mode"]==mode and history["job"]["ms"]==ms and
                  history["job"]["panels"]==list(base.PANELS), "group")
            initial=history["observations"][s]["initial"]
            if identity is None:
                identity=initial
            check(identity==initial,"different policy initializations")
            folder = target/"runs"/key/history["locations"][s]/s
            file = folder/f"u{update}.pt"
            meta = history["observations"][s]["saved"][str(update)]
            check(sha(file) == meta["sha256"], "checkpoint")
            cp = t.load(file, map_location="cpu", weights_only=True)
            check((cp["seed"], cp["task"], cp["arm"], cp["ms"], cp["updates"]) ==
                  (seed,"spin","motion",ms,update), "protocol")
            agent = h.Agent(t.device("cpu"),seed)
            agent.actor.load_state_dict(cp["actor"])
            check(h.digest(agent.actor.state_dict()) == meta["actor"] == cp["actor_hash"], "weights")
            original = folder/f"evaluation-{update}.json"
            check(sha(original) == history["evaluation"][s][str(update)]["sha256"], "score record")
            rows = read(original)
            repeats = []
            for j, scenario in enumerate(base.PANELS):
                result, poses = evaluate("spin",agent.actor.eval(),scenario,32,dt=1.,keep=True)
                base.validate_panel(result)
                result.pop("seconds")
                check(result == rows[j], "native panel drift")
                repeats.append(result)
                if panel == j:
                    state = poses[:,idx].numpy().copy()
                    q = {k:v[idx] for k,v in result["per_case"].items()}
            load_series(state,q)
            states.append(state)
            group.append(dict(update=update, checkpoint=meta["sha256"], actor=meta["actor"], score=sha(original),
                all_success=sum(row["success"] for row in rows), all_drop=sum(row["drop"] for row in rows),
                snapshot_pass=base.qualified(repeats), case=q))
            if other is not None:
                group[-1].update(train_ms=ms,layout=mode)
            print(seed,update,idx,q["qualified"],q["hold"],q["support_yaw"],flush=True)
        cases.append(dict(group=key, seed=seed, panel=panel+1, scenario=base.PANELS[panel], case_index=idx,
                          title=title, pair=group))
    path = out/"poses.npz"
    np.savez_compressed(path, series=np.stack(states))
    write(out/"pairs.json",dict(plan=PLAN if other is None else [PLAN,SECOND], pairs=cases, poses=sha(path), fps=20, commands=100,
          train_ms=5 if other is None else [5,2], judge_ms=1, duration_s=15, verified_panels=12, verified_cases=384,
          scope="Selected paired re-evaluations. All fields except elapsed time equal archived native scores."))


def render(data, assets, folder, dest):
    import numpy as np
    import mujoco as mj
    from PIL import Image, ImageDraw, ImageFont
    from tools.rf_replay26 import render_model
    proof = read(folder/"pairs.json")
    across=proof["plan"]==[PLAN,SECOND]
    check((proof["plan"]==PLAN or across) and proof["poses"]==sha(folder/"poses.npz"),"motion proof")
    check(proof["train_ms"]==([5,2] if across else 5) and proof["judge_ms"]==1 and
          proof["fps"]==20 and proof["commands"]==100, "clock proof")
    dest.mkdir(exist_ok=False, parents=True)
    with np.load(folder/"poses.npz", allow_pickle=False) as r:
        states = r["series"]
    m = render_model(data,assets,dest)
    m.vis.quality.offsamples = 2
    cam = mj.MjvCamera()
    cam.lookat[:] = [.087,0.,.015]
    cam.azimuth, cam.elevation, cam.distance = 125,-54,.367
    opt = mj.MjvOption()
    opt.geomgroup[:] = 0
    opt.geomgroup[2] = 1
    opt.sitegroup[:] = 0
    d = mj.MjData(m)
    fonts = Path("/usr/share/fonts/truetype/dejavu")
    light, faint, yellow = "#f1f5fa","#a1b4c9","#ffc164"
    shades = ("#7eb8ff","#58dfba")
    def font(name, size):
        return ImageFont.truetype(str(fonts/f"DejaVuSans{name}.ttf"), size)
    title, medium, label, small, number = (font("-Bold",32), font("-Bold",22), font("Mono",18),
                                           font("",17), font("-Bold",33))
    result = dest/("hand-step27.mp4" if across else "hand-pairs27.mp4")
    cmd = ["ffmpeg","-nostdin","-loglevel","error","-f","rawvideo","-pix_fmt","rgb24","-s","1536x936",
           "-r","20","-i","pipe:0","-an","-c:v","libx264","-threads","2","-crf","17","-pix_fmt","yuv420p",
           "-movflags","+faststart",str(result)]
    with mj.Renderer(m,height=462,width=736) as renderer, subprocess.Popen(cmd,stdin=subprocess.PIPE) as video:
        for k,(a,group) in enumerate(zip(CASES,proof["pairs"],strict=True)):
            check([group["seed"],group["panel"],group["case_index"]]==[a[1],a[2]+1,a[3]],"case binding")
            if across:
                check(group["title"]==PAIRED_TITLES[k] and
                      [(q["update"],q["train_ms"]) for q in group["pair"]]==[(512,5),(512,2)], "step pair")
            pair = states[2*k:2*k+2]
            series = [load_series(v,q["case"]) for v,q in zip(pair,group["pair"],strict=True)]
            top = 416 if k==2 else 225
            lower = -20
            if across:
                # The two traces must always use the same range, including negative rotations.
                top=max(225,math.ceil(max(float(r[0].max()) for r in series)/45)*45+10)
                lower=min(-20,math.floor(min(float(r[0].min()) for r in series)/20)*20-5)
            for frame in range(100):
                page = Image.new("RGB",(1536,936),"#0b1420")
                paint = ImageDraw.Draw(page)
                def text(x,y,txt,face=small,color=light):
                    paint.text((x,y),txt,font=face,fill=color)
                text(30,17,f"ROBOFIDELITY    /    LEAP HAND     ·     0{k+1} OF 03", label,shades[1])
                text(28,46,group["title"],title)
                text(1100,18,"PPO  512      NATIVE TEST  1 ms" if across else "TRAIN  5 ms     NATIVE TEST  1 ms",label,faint)
                text(1100,52,f"SEED {a[1]}   PANEL {a[2]+1}   CASE {a[3]:02d}",label)
                for side in range(2):
                    x = 22+side*756
                    q = group["pair"][side]
                    yaw, tips, changes, held, live, last = series[side]
                    i = min(last,frame)
                    col = shades[side]
                    paint.rounded_rectangle((x,101,x+735,861),radius=13,fill="#121f30")
                    paint.rectangle((x,106,x+6,166),fill=col)
                    text(x+20,118,f"TRAIN  {q['train_ms']} ms" if across else f"PPO  {q['update']}",medium,col)
                    noun="drop" if across and q["all_drop"]==1 else "drops"
                    text(x+188,121,f"{q['all_success']}/64 passed    {q['all_drop']} {noun}",label,faint)
                    text(x+533,121,("SNAPSHOT PASS" if q["snapshot_pass"] else "SNAPSHOT FAIL"),label,
                         col if q["snapshot_pass"] else yellow)
                    mj.mj_resetDataKeyframe(m,d,m.key("home").id)
                    d.qpos[:] = pair[side][i,:23]
                    d.qvel[:] = pair[side][i,23:45]
                    mj.mj_forward(m,d)
                    renderer.update_scene(d,camera=cam,scene_option=opt)
                    pixels = np.maximum(renderer.render(),np.array([7,14,23],dtype=np.uint8))
                    page.paste(Image.fromarray(pixels),(x,166))
                    text(x+18,182,f"{(i+1)*.05:.2f} s",label,faint)
                    if not live[i]:
                        status="DROP  /  FRAME HELD"
                    elif frame == 99:
                        status="CASE PASS" if q["case"]["qualified"] else "CASE FAIL"
                    else:
                        status="SETTLING" if i<6 else "SUPPORTED" if pair[side,i,63] else "NO SUPPORT"
                    text(x+18,211,status,label,yellow if not live[i] or status=="CASE FAIL" else col)
                    for n,s in enumerate(("I","M","R","T")):
                        px = x+570+38*n
                        touch = int(tips[i]) & (1<<n)
                        paint.rounded_rectangle((px,181,px+29,211),radius=5,fill=col if touch else "#1f3044")
                        text(px+9,184,s,label,"#0b1420" if touch else faint)
                    text(x+20,644,"Supported turn",small,faint)
                    angle = 0. if across and abs(yaw[i])<.05 else yaw[i]
                    text(x+18,666,f"{angle:.1f}°",number,col)
                    text(x+269,644,"Contact changes",small,faint)
                    text(x+268,666,f"{int(changes[i])} / 2",number)
                    text(x+505,644,"Final grip streak",small,faint)
                    text(x+504,666,f"{held[i]} / 10",number)
                    lo,hi = x+21,x+714
                    def point(j,val):
                        return (lo+round((hi-lo)*j/99),826-round(99*float(np.clip((val-lower)/(top-lower),0,1))))
                    ty = point(0,180)[1]
                    for bar in range(lo,hi,11):
                        paint.line((bar,ty,bar+5,ty),fill=yellow,width=2)
                    text(x+643,ty-24,"180°",label,yellow)
                    if i:
                        paint.line([point(a0,yaw[a0]) for a0 in range(i+1)],fill=col,width=4)
                    cx,cy = point(i,yaw[i])
                    paint.ellipse((cx-5,cy-5,cx+5,cy+5),fill=light)
                    text(lo,830,"0 s",small,faint)
                    text(hi-29,830,"5 s",small,faint)
                text(26,887,"Same native scene   /   20 Hz replay   /   selected cases",label,faint)
                text(920,887,"I  index      M  middle      R  ring      T  thumb",label,faint)
                if frame in (14,42,99):
                    page.save(dest/f"case-{k}-{frame}.png")
                video.stdin.write(page.tobytes())
        video.stdin.close()
        check(video.wait() == 0, "ffmpeg")
    info = json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
                          "-show_entries","stream=nb_read_frames,width,height,duration","-of","json",str(result)]))
    stream, = info["streams"]
    check(int(stream["nb_read_frames"]) == 300 and float(stream["duration"]) == 15., "video coverage")
    write(dest/"video.json", dict(**proof, name=result.name, bytes=result.stat().st_size, sha256=sha(result), stream=stream))


if __name__ == "__main__":
    check(os.getenv("CUDA_VISIBLE_DEVICES") == "-1", "CPU only")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("record","step","render"))
    p.add_argument("paths", nargs="+", type=Path)
    args = p.parse_args()
    if args.mode == "record":
        record(*args.paths)
    elif args.mode == "step":
        original,current,dest=args.paths
        record(original,dest,other=current)
    else:
        os.environ["MUJOCO_GL"] = "osmesa"
        os.environ["PYOPENGL_PLATFORM"] = "osmesa"
        render(*args.paths)
