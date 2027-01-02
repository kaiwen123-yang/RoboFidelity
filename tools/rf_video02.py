"""Re-run registered Go2 checkpoints on the same 36 native E12 cases. Never substitute CPU for GPU."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools.rf_drift29 import receipt
from tools.rf_pool import check,read,sha,write

SIGNAL="anchor30/signal"
EARLY="joint30/earlyonly"
JOINT="joint30/joint"
CASES=((2319028,SIGNAL,EARLY,"Early intervention","gain"),
       (2319043,EARLY,JOINT,"Same prefix, different finish","decline"),
       (2319029,SIGNAL,JOINT,"Balance and forward motion","survival"),
       (2319031,SIGNAL,EARLY,"Risk after early intervention","hazard"),
       (2319045,JOINT,"grade30/hml8","An unflagged policy","gain"))
LABELS={SIGNAL:"128 from start", EARLY:"Early protection",
        JOINT:"Two-stage rule", "grade30/hml8":"Tiered tolerance + full tail"}
FPS=25
W,H=1440,810


def target(code,a,b):
    if code=="survival":
        return (a["fall"] and not b["fall"] and not b["pass"] and not b["before"],
                a["fall"] and not b["fall"])
    if code=="hazard":
        return (not a["fall"] and b["fall"],b["fall"])
    if code=="decline":
        return (a["pass"] and b["fall"], a["pass"] and not b["pass"])
    check(code=="gain","scene type")
    return (a["fall"] and b["pass"],not a["pass"] and b["pass"])


def pick(choices,focus):
    """The old GPU panel alone chooses one example. CPU observations cannot affect selection."""
    rank=[]
    for pos,(a,b) in enumerate(choices):
        primary,secondary=target(focus,a,b)
        rank.append((int(primary),int(secondary),-pos))
    item=max(rank)
    return -item[2],list(item[:2])


def source(base,key,seed):
    d,name=key.split("/")
    root=base/d
    train=receipt(root,name)
    label=name+"-u512"
    trial=receipt(root,label)
    path=root/"runs"/name/"workers"/str(seed)/"update-000512.pt"
    raw=root/"runs"/label/"scores-rows.json"
    snap=train["snapshots"][str(seed)]["512"]
    check(sha(path)==snap["sha256"] and sha(raw)==trial["raw"],"weight or score drift")
    check(read(root/"lanes-complete.json")["plan"]==train["plan"]==trial["plan"],"frozen source")
    rows={r["panel"]:r for r in read(raw)["rows"] if r["seed"]==seed}
    check(len(rows)==3 and all(r["actor"]==snap["actor"] and r["checkpoint"]==snap["sha256"]
                               for r in rows.values()),"evaluation identity")
    return dict(key=key,plan=train["plan"],weights=snap["sha256"],actor=snap["actor"],exam=trial["raw"],
                strict=sum(r["strict"] for r in rows.values()),falls=sum(r["all384"]["fall"] for r in rows.values())),path,rows


def jobs(root):
    p=dict(build=dict(cpu=True,kind="build",python="py40"))
    for i,(seed,a,b,_,focus) in enumerate(CASES):
        refs=[source(root.parent,k,seed)[0] for k in (a,b)]
        p[f"pair-{i}"]=dict(kind="pair",seed=seed,focus=focus,refs=refs,python="py40",cpu=True,needs=["build"])
    p["report"]=dict(cpu=True,kind="summary",python="py40",needs=[k for k in p if k.startswith("pair-")])
    p["render"]=dict(cpu=True,kind="render",python="py40",needs=["report"])
    return p


def gpu(panel,index):
    check(64<=index<384,"stopping scene")
    def flag(name):
        bits=bytes.fromhex(panel["mask"][name])
        offset=index-64
        return bool(bits[offset//8] & (1<<(offset%8)))
    return {"pass":flag("exchange_joint"),"fall":bool(panel["reason"][index]&1),
            "before":flag("before"),"first":panel["first"][index],"reason":panel["reason"][index],
            "settled":flag("dense_settled"),"exchanges":panel["exchange"][index-64]}


def pair(root,folder,j):
    import numpy as np
    from tools import rf_cpu_lane as lane
    from robofidelity import strict
    lib=root/"runs/build/lib"
    check(receipt(root,"build")["files"]=={p.name:sha(p) for p in lib.glob("*.so")},"native libraries")
    lane.bind(lib)
    check(lane.mj.__version__=="4.0.0","native engine")
    ids,cmd=strict.commands(False,sets=1)
    check(len(ids)==36,"same E12 subset")
    stops=np.flatnonzero(cmd["stop"]>=0)
    seed=j["seed"]
    originals=[source(root.parent,r["key"],seed) for r in j["refs"]]
    check([r[0] for r in originals]==j["refs"],"input binding")
    def rows(bank):
        return [gpu(bank[ids[i][0]],ids[i][1]) for i in stops]
    aligned=[rows(r[2]) for r in originals]
    k,priority=pick(list(zip(*aligned,strict=True)),j["focus"])
    idx=int(stops[k])
    records=[]
    arrays=dict(request=cmd["request"][:,idx],omega=cmd["omega"][:,idx])
    check(len(stops)==30,"strict subset")
    for side,(ref,file,_) in enumerate(originals):
        t=lane.t
        obj=t.load(file,map_location="cpu",weights_only=True)
        check((obj["seed"],obj["update"])==(seed,512),"policy")
        actor=lane.net(12)
        actor.load_state_dict(obj["actor"])
        h=hashlib.sha256()
        for name,x in sorted(actor.state_dict().items()):
            h.update(name.encode())
            h.update(x.contiguous().numpy().tobytes())
        check(h.hexdigest()==ref["actor"],"actor checksum")
        original=lane.Plant.act
        frames=[]
        def tap(p,*args,**kwargs):
            result=original(p,*args,**kwargs)
            frames.append((p.q[idx].copy(),p.v[idx].copy(),p.fz[:,idx].copy()))
            return result
        with patch.object(lane.Plant,"act",tap):
            result,plant=lane.drive(actor.eval(),ids,cmd,lane.physics(.2,engine=True))
        check(not plant.warnings() and result["worlds"]==36 and result["out_of"]==30,"native screen")
        stricts=np.unpackbits(np.frombuffer(bytes.fromhex(result["mask"]),dtype=np.uint8))[:30]
        flags=np.unpackbits(np.frombuffer(bytes.fromhex(result["flags"]),dtype=np.uint8).reshape(-1,7),axis=0)[:30]
        check(np.array_equal(stricts,flags.all(1)) and stricts.sum()==result["strict"],"case count")
        first=int(result["first"][idx])
        length=min(first+1,600)
        check(length<=len(frames)<=600,"stop clock")
        for name,v in zip(("q","v","fz"),zip(*frames[:length],strict=True),strict=True):
            arrays[name+str(side)]=np.stack(v)
        matches=sum(bool(stricts[q])==r["pass"] for q,r in enumerate(aligned[side]))
        records.append(dict(original=ref,original_case=aligned[side][k],native=result,
                            native_pass=bool(stricts[k]),native_reason=int(result["reason"][idx]),
                            native_cases_match=matches,native_flags=flags[k].tolist(),duration=length))
    np.savez_compressed(folder/"states.npz",**arrays)
    result=dict(eligible=True,seed=seed,records=records,chosen=list(ids[idx]),slot=idx,priority=priority,
                stop=int(cmd["stop"][idx]),restart=int(cmd["restart"][idx]),support=30,
                selection="First preferred original GPU case in the first 36-command CPU set. No reselection.",
                poses=sha(folder/"states.npz"),formal_speedup=None)
    write(folder/"comparison.json",result)
    return result


def summary(root,j):
    pairs=[]
    for key in j["needs"]:
        r=receipt(root,key)
        info=read(root/"runs"/key/"comparison.json")
        check(all(r[k]==v for k,v in info.items()) and sha(root/"runs"/key/"states.npz")==r["poses"],"pair")
        pairs.append(info)
    return dict(eligible=True,pairs=pairs,source=sha(Path(__file__)),formal_speedup=None,
                scope="Selected CPU re-simulation, fixed GPU decision and endpoint counts reported separately.")


def render(root,folder):
    """Use the recorded physical poses. No retiming, simulated extra poses or reward changes."""
    from PIL import Image,ImageDraw,ImageFont
    import numpy as np
    from tools import rf_cpu_lane as lane
    lane.bind(root/"runs/build/lib")
    model=lane.MODEL
    mj=lane.mj
    data=mj.MjData(model)
    model.vis.quality.offsamples=2
    model.vis.global_.offwidth=688
    model.vis.global_.offheight=366
    camera=mj.MjvCamera()
    mj.mjv_defaultCamera(camera)
    camera.distance,camera.azimuth,camera.elevation=1.12,121,-17
    font_root="/usr/share/fonts/truetype/dejavu/DejaVuSans"
    font={k:ImageFont.truetype(font_root+("-Bold" if k in (21,24,31) else "")+".ttf",k)
          for k in (15,16,17,18,20,21,24,31)}
    labels=("BEFORE","STOP","SPEED","MOVE","POSITION","SUPPORT")
    ink="#F2F7FA"
    dim="#9EB5C5"
    colors=("#79D9D6","#FFBC77")
    dest=folder/"policy-pairs02.mp4"
    check(not dest.exists(),"new media only")
    command=["ffmpeg","-nostdin","-v","error","-n","-f","rawvideo","-pix_fmt","rgb24","-s",f"{W}x{H}",
             "-r",str(FPS),"-i","-","-an","-c:v","libx264","-threads","1","-preset","veryfast",
             "-crf","18","-pix_fmt","yuv420p","-movflags","+faststart",str(dest)]
    source=receipt(root,"report")
    check(source["source"]==sha(Path(__file__)),"renderer or recorded version changed")
    total=0
    with mj.Renderer(model,height=366,width=688) as renderer:
        ff=subprocess.Popen(command,stdin=subprocess.PIPE)
        try:
            for i,case in enumerate(source["pairs"]):
                path=root/f"runs/pair-{i}/states.npz"
                check(sha(path)==case["poses"],"pose source")
                with np.load(path,allow_pickle=False) as d:
                    traces={k:d[k] for k in d.files}
                hold={}
                panel,index=case["chosen"]
                obs=[]
                for h,side in enumerate(case["records"]):
                    q=traces[f"q{h}"]
                    v=traces[f"v{h}"]
                    tilt=np.degrees(np.arccos(np.clip(1-2*(q[:,4]**2+q[:,5]**2),-1,1)))
                    speed=np.linalg.norm(v[:,:2],axis=1)
                    check(len(q)==side["duration"]==len(speed),"video time")
                    obs.append((q,tilt,speed))
                stop=case["stop"]
                restart=case["restart"]
                for step in range(1,600,2):
                    canvas=Image.new("RGB",(W,H),"#091827")
                    draw=ImageDraw.Draw(canvas)
                    def text(x,y,s,size=18,color=ink,anchor="la"):
                        draw.text((x,y),str(s),fill=color,font=font[size],anchor=anchor)
                    text(24,14,f"ROBOFIDELITY    /    GO2     +     STOP AND RESTART          {i+1:02d}   /   {len(CASES):02d}",16,colors[0])
                    text(24,41,CASES[i][3],31)
                    text(1416,16,f"Seed {case['seed']}     /     {panel}   {index:03d}     /     Update 512",18,dim,"ra")
                    stage="APPROACH" if step<stop else "STOP" if step<restart else "RESTART"
                    text(1416,48,f"{stage}      {(step+1)/50:05.2f} s",24,ink,"ra")
                    for h,side in enumerate(case["records"]):
                        x=24+704*h
                        color=colors[h]
                        q,tilt,speed=obs[h]
                        a=min(step,len(q)-1)
                        ref=side["original"]
                        draw.rounded_rectangle((x,99,x+688,736),radius=12,fill="#132C40")
                        text(x+16,110,LABELS[ref["key"]],21,color)
                        text(x+673,113,f"GPU  {ref['strict']} / 960    |    {ref['falls']} falls",17,ink,"ra")
                        if step<len(q) or h not in hold or hold[h][0]!=a:
                            camera.lookat[:]=[q[a,0],q[a,1],.21]
                            data.qpos[:]=q[a]
                            data.qvel[:]=traces[f"v{h}"][a]
                            mj.mj_forward(model,data)
                            renderer.update_scene(data,camera=camera)
                            hold[h]=(a,Image.fromarray(renderer.render().copy()))
                        canvas.paste(hold[h][1],(x,149))
                        if side["native_reason"] and a==len(q)-1:
                            draw.rounded_rectangle((x+14,164,x+267,196),7,fill="#652E28")
                            text(x+26,168,f"TERMINAL    /    {len(q)/50:.2f} s held",17,"#FFE4D3")
                        text(x+16,529,f"Tilt   {tilt[a]:5.1f} deg         Height   {q[a,2]:.3f} m         Speed   {speed[a]:.2f} m/s",18)
                        l,r=x+17,x+670
                        def col(z):
                            return round(l+(r-l)*z/600)
                        draw.rectangle((l,568,r,637),fill="#091827")
                        draw.rectangle((col(stop),568,col(restart),637),fill="#304B60")
                        def path(values,shade):
                            coords=[(col(j),634-round(min(.75,max(0,float(value)))*82)) for j,value in enumerate(values)]
                            if len(coords)>1:
                                draw.line(coords,fill=shade,width=2)
                        path(np.abs(traces["request"]),"#A5B4C1")
                        path(speed[:a+1],color)
                        draw.line((col(step),567,col(step),638),fill=ink,width=2)
                        text(l,648,"SPEED",15,color)
                        text(l+74,648,"TARGET     /     Shading marks the commanded stop",15,dim)
                        status="PASS" if side["native_pass"] else "FAIL"
                        prior="PASS" if side["original_case"]["pass"] else "FAIL"
                        reason=next((s for s,b in zip(("TERMINATION",*labels),side["native_flags"],strict=True)
                                     if not b),"ALL CHECKS MET")
                        text(l,686,f"This case     CPU {status}   /   GPU {prior}",18,ink)
                        text(r,686,reason,18,color,"ra")
                    text(24,761,"Native CPU replay    /    0.2 ms physics    /    20 ms control    /    Same commands and camera",17,dim)
                    text(1416,761,"GPU panel totals are from the original E12.",17,ink,"ra")
                    ff.stdin.write(canvas.tobytes())
                    total+=1
                print("rendered",case["seed"],total,flush=True)
        finally:
            ff.stdin.close()
            check(ff.wait()==0,"video writer")
    check(total==300*len(CASES),"movie length")
    verify=["ffprobe","-v","error","-show_entries","stream=codec_type,nb_frames,avg_frame_rate,width,height",
            "-of","json",str(dest)]
    stream,=json.loads(subprocess.check_output(verify))["streams"]
    check(stream["codec_type"]=="video" and int(stream["nb_frames"])==total and
          stream["avg_frame_rate"]=="25/1" and (stream["width"],stream["height"])==(W,H),"encoded frames")
    write(folder/"movie.json",dict(name=dest.name,sha256=sha(dest),bytes=dest.stat().st_size,frames=total,
          fps=FPS,duration_s=total/FPS,inputs=sha(root/"receipts/report.json"),stream=stream))


def movie_receipt(folder):
    r=read(folder/"movie.json")
    check(sha(folder/"policy-pairs02.mp4")==r["sha256"] and
          r["frames"]==r["fps"]*r["duration_s"],"encoded file")
    return dict(eligible=True,**r)


def measure(root,folder,j):
    from tools import rf_cpu_lane as lane
    if j["kind"]=="build":
        lane.bind(folder/"lib")
        return dict(eligible=lane.mj.__version__=="4.0.0",files={p.name:sha(p) for p in (folder/"lib").glob("*.so")})
    if j["kind"]=="pair":
        return pair(root,folder,j)
    if j["kind"]=="summary":
        r=summary(root,j)
        write(folder/"comparison.json",r)
        return r
    check(j["kind"]=="render" and os.environ["CUDA_VISIBLE_DEVICES"]=="-1","CPU rendering only")
    env=dict(os.environ,MUJOCO_GL="osmesa",PYOPENGL_PLATFORM="osmesa",LP_NUM_THREADS="1",
             LD_PRELOAD="/usr/lib/x86_64-linux-gnu/libstdc++.so.6")
    subprocess.run([sys.executable,"-B","-u",str(Path(__file__).resolve()),str(root),str(folder)],
                   check=True,env=env)
    return movie_receipt(folder)


if __name__=="__main__":
    check(os.environ["CUDA_VISIBLE_DEVICES"]=="-1" and os.environ["MUJOCO_GL"]=="osmesa","no GPU")
    render(Path(sys.argv[1]),Path(sys.argv[2]))
