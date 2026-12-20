"""CPU-only 12 s paired diagnostics. The source of official scores remains E12."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import rf_policy_rollout as r
from tools.rf_world_state import check, load, digest


def rollout(root, wave, seed, mode):
    import collect as fx
    mj, np, t = fx.mj, fx.np, fx.torch
    r.fx, r.torch, r.np = fx, t, np
    r.cfg, _ = r.inputs(ROOT/"assets/go2")
    r.schedules = fx.draw(t.arange(32), t.ones(32, dtype=t.long), 8015)
    if wave == "legacy":
        old = load(root/"audit20/summary.json")
        path = root/"inputs/actors/fixed-8015.pt"
        expected = old["checkpoints"]["fixed-8015"]
        check(r.schedules.tolist() == old["plan"], "commands")
    else:
        data = load(root/"behave18/records"/(wave+".json"))
        path = root/"behave18/run"/wave/str(seed)/"update-000512.pt"
        expected = data["learners"][str(seed)]["checkpoints"]["512"]["checkpoint"]
    check(digest(path) == expected, "checkpoint")
    ck = t.load(path, map_location="cpu", weights_only=True)
    check(ck["seed"] == seed and ck["update"] == 512, "identity")
    nn = t.nn
    net = nn.Sequential(nn.Linear(45,128),nn.ELU(),nn.Linear(128,128),nn.ELU(),nn.Linear(128,12))
    net.load_state_dict(ck["actor"])
    r.networks = {wave:(net.eval(),ck["logstd"].exp())}
    slots, logs = {}, [[] for _ in range(32)]

    class Tap:
        @staticmethod
        def MjData(model):
            d = mj.MjData(model)
            slots[id(d)] = len(slots)
            return d

        @staticmethod
        def mj_step(m, d, nstep):
            mj.mj_step(m,d,nstep=nstep)
            logs[slots[id(d)]].append(d.qpos.copy())

    noise = None if mode=="det" else 71051
    with patch.object(r, "mj", Tap, create=True):
        result = r.execute((wave,mode,noise))
    check([len(x) for x in logs] == [min(i+1,600) for i in result["first"]], "clock")
    if wave == "legacy":
        ref, = [a for a in old["results"] if (a["name"],a["rule"],a["seed"])==("fixed-8015",mode,noise)]
        result["historical_match"] = dict(trace=ref["trace"]==result["trace"],bits=ref["bits"]==result["bits"],
                                          first=ref["first"]==result["first"],old_falls=ref["fell"])
    result.update(checkpoint=expected, torch=str(t.__version__),mujoco=mj.__version__,numpy=np.__version__)
    return result, logs


def movie(root, name, pairs, slot):
    import collect as fx
    from PIL import Image, ImageDraw, ImageFont
    mj,np = fx.mj, fx.np
    m,_ = fx.fresh()
    m.vis.quality.offsamples = 1
    m.vis.global_.offwidth, m.vis.global_.offheight = 480, 312
    d = mj.MjData(m)
    cam=mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.distance,cam.azimuth,cam.elevation=1.15,120,-16
    font=ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",16)
    out=root/"audit20"/(name+".mp4")
    summaries=[]
    for row,logs in pairs:
        array=np.asarray(logs[slot])
        ang=np.degrees(np.arccos(np.clip(1-2*(array[:,4]**2+array[:,5]**2),-1,1)))
        row["displayed"] = dict(slot=slot,frames=len(array),peak_tilt_deg=float(ang.max()),
            first10_ms=next(((i+1)*20 for i,x in enumerate(ang) if x>10),None),
            height_final_m=float(array[-1,2]),qpos_sha=hashlib.sha256(array.tobytes()).hexdigest(),
            samples=[[20*(i+1),round(float(x[2]),5),round(float(ang[i]),3),round(float(x[0]),4)]
                     for i,x in enumerate(array) if (i+1)%10==0 or i==len(array)-1])
        summaries.append(row)
    frames=max(len(a[slot]) for _,a in pairs)
    with mj.Renderer(m,height=312,width=480) as renderer:
        cmd=["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","960x384","-r","50",
             "-i","-","-an","-c:v","libx264","-threads","2","-crf","19","-pix_fmt","yuv420p","-movflags","+faststart",str(out)]
        p=subprocess.Popen(cmd,stdin=subprocess.PIPE)
        cache={}
        try:
            for i in range(frames):
                canvas=Image.new("RGB",(960,384),"#101E2D")
                draw=ImageDraw.Draw(canvas)
                for j,(row,a) in enumerate(pairs):
                    qs=a[slot]
                    q=qs[min(i,len(qs)-1)]
                    x=480*j
                    cam.lookat[:]=[q[0],q[1],.2]
                    d.qpos[:]=q
                    mj.mj_forward(m,d)
                    if i<len(qs):
                        renderer.update_scene(d,camera=cam)
                        cache[j]=Image.fromarray(renderer.render())
                    canvas.paste(cache[j],(x,36))
                    draw.text((x+12,7),f"{row['name']}   |   {row['rule']}   |   seed {row['policy_seed']}",font=font,fill="#7CE8D0")
                    deg=np.degrees(np.arccos(np.clip(1-2*(q[4]**2+q[5]**2),-1,1)))
                    stopped=i>=len(qs)-1 and row["bits"][slot]!=0
                    label="TERMINAL / HELD" if stopped else f"z {q[2]:.3f} m"
                    draw.text((x+12,355),f"{min(i+1,len(qs))*.02:5.2f} s   |   tilt {deg:4.1f} deg   |   {label}",
                              font=font,fill="#FFA878" if stopped else "white")
                p.stdin.write(canvas.tobytes())
        finally:
            p.stdin.close()
            check(p.wait()==0,"ffmpeg")
    out.with_suffix(".json").write_text(json.dumps(dict(frames=frames,fps=50,schedule=8015,slot=slot,
        command=r.schedules[slot].tolist(),source=digest(__file__),video=digest(out),results=summaries),
        allow_nan=False,indent=2)+"\n")
    print(out,frames,[(a["displayed"]["frames"],a["fell"],a.get("historical_match")) for a in summaries])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("scene",choices=["legacy","screen"])
    opt=p.parse_args()
    check(os.environ["CUDA_VISIBLE_DEVICES"]=="-1" and os.environ["CODEX_HOOK"]=="0","cpu")
    jobs=([("legacy",8015,"det"),("legacy",8015,"sample_front")] if opt.scene=="legacy" else
          [("c01-high",941003,"det"),("c01-N_event",941003,"det")])
    pairs=[]
    for wave,seed,mode in jobs:
        row,logs=rollout(opt.root,wave,seed,mode)
        row["policy_seed"]=seed
        pairs.append((row,logs))
    movie(opt.root,opt.scene,pairs,0)
